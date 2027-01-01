"""Отдельный вектор запроса, локальный поиск и объединение рангов."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from typing import Protocol

import sqlalchemy as sa
from sqlalchemy.dialects.sqlite import insert

from .catalog import InputError
from .embeddings import EmbeddingProfile, list_embedding_profiles, load_embedding_profile
from .file_policy import FilePolicy
from .settings.profiles import config_dir
from .storage.models import SearchChunk
from .storage.vector_schema import vectors

PREPROCESSING = "question-text-1"


def require_numpy():
    try:
        import numpy as np
    except ImportError:
        raise InputError("Для семантического поиска требуется NumPy.") from None
    return np


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def document(chunk):
    return chunk.text if chunk.question is None else chunk.question + "\n" + chunk.text


def check_profile(base_dir, profile, *, required=False):
    """Явный локальный тестовый адаптер может не иметь записи в YAML."""
    path = config_dir(base_dir) / "models.yaml"
    try:
        if not (required or profile._configured or not profile.is_local):
            if not path.is_file() or profile.name not in list_embedding_profiles(path):
                return False
        if load_embedding_profile(profile.name, path) == profile:
            return True
    except (ValueError, OSError):
        pass
    raise InputError("Изменился или недоступен доверенный профиль эмбеддингов.")


def encode(values, dimension):
    """Точный переносимый формат little-endian float32, без pickle."""
    np = require_numpy()
    try:
        if len(values) == dimension and all(type(x) in (int, float) for x in values):
            with np.errstate(over="raise", invalid="raise"):
                array = np.asarray(values, dtype="<f4")
            if array.shape == (dimension,) and np.isfinite(array).all() and array.any():
                return array.tobytes()
    except (OverflowError, FloatingPointError, ValueError, TypeError):
        pass
    raise InputError("Нужен конечный ненулевой вектор заданной размерности.")


def decode(blob, dimension):
    np = require_numpy()
    if type(blob) is bytes and len(blob) == 4 * dimension:
        array = np.frombuffer(blob, dtype="<f4")
        if np.isfinite(array).all() and array.any():
            return array
    raise InputError("Некорректный вектор. Обновите индекс эмбеддингов.")


@dataclass(frozen=True)
class SemanticQuery:
    profile: EmbeddingProfile
    query_hash: str
    vector: bytes = field(repr=False)
    mode: str = "hybrid"
    rerank: bool = False

    @classmethod
    def from_vector(cls, profile, text, vector, *, mode="hybrid", rerank=False):
        profile.validate()
        if not isinstance(text, str) or not text.strip():
            raise InputError("Нужен непустой запрос для векторизации.")
        obj = cls(profile, digest(text), encode(vector, profile.dimension), mode, rerank)
        obj.validate(text)
        return obj

    def validate(self, text):
        self.profile.validate()
        FilePolicy(self.profile.api_key_env).check_text(text, "векторный запрос")
        if self.query_hash != digest(text):
            raise InputError("Вектор создан для другого запроса.")
        if self.mode not in ("hybrid", "semantic") or type(self.rerank) is not bool:
            raise InputError("Некорректный режим поиска или ранжирования.")
        decode(self.vector, self.profile.dimension)


@dataclass(frozen=True)
class EmbeddingUpdate:
    added: int
    reused: int
    unchanged: int


class VectorStore(Protocol):
    def read(self, db, project_id, profile, expected): ...
    def write(self, db, profile, rows): ...
    def scores(self, db, project_id, query, expected): ...


class SQLiteVectorStore:
    """На входе только UUID из заново проверенной области текущего проекта."""

    @staticmethod
    def require_schema(db):
        require_numpy()
        if not sa.inspect(db.connection()).has_table("chunk_embeddings") or db.scalar(
                sa.text("SELECT version_num FROM alembic_version")) != "0006":
            raise InputError("Для эмбеддингов нужна миграция Alembic -n semantic до 0006.")

    def read(self, db, project_id, profile, expected):
        self.require_schema(db)
        ids = tuple(expected)
        for offset in range(0, len(ids), 256):
            statement = sa.select(vectors).join(SearchChunk, vectors.c.chunk_id == SearchChunk.id).where(
                SearchChunk.project_id == project_id,
                vectors.c.embedding_space_id == profile.space_id,
                vectors.c.chunk_id.in_(ids[offset:offset + 256]))
            for row in db.execute(statement):
                if (row.dimension != profile.dimension or row.embedding_model != profile.model
                        or row.revision != profile.revision or row.preprocessing_version != PREPROCESSING
                        or row.content_hash != expected[row.chunk_id]
                        or type(row.vector_blob) is not bytes
                        or row.vector_hash != sha256(row.vector_blob).hexdigest()):
                    continue
                try:
                    decode(row.vector_blob, row.dimension)
                except InputError:
                    continue
                yield row.chunk_id, row.vector_blob

    def write(self, db, profile, rows):
        if not rows:
            return
        stmt = insert(vectors)
        db.execute(stmt.on_conflict_do_update(
            index_elements=["chunk_id", "embedding_space_id"],
            set_={col.name: stmt.excluded[col.name] for col in vectors.c if not col.primary_key}),
            [dict(chunk_id=uid, embedding_space_id=profile.space_id, embedding_model=profile.model,
                  revision=profile.revision, dimension=profile.dimension, preprocessing_version=PREPROCESSING,
                  content_hash=key, vector_blob=blob, vector_hash=sha256(blob).hexdigest())
             for uid, key, blob in rows])

    def scores(self, db, project_id, query, expected):
        from itertools import islice

        np = require_numpy()
        dim = query.profile.dimension
        target = decode(query.vector, dim).astype(np.float64)
        target /= np.linalg.norm(target)
        scores = {}
        rows = self.read(db, project_id, query.profile, expected)
        while batch := list(islice(rows, min(256, 1048576 // dim))):
            matrix = np.frombuffer(b"".join(blob for _, blob in batch), dtype="<f4")
            matrix = matrix.reshape(-1, dim).astype(np.float64)
            values = (matrix @ target) / np.linalg.norm(matrix, axis=1)
            scores.update((row[0], float(score)) for row, score in zip(batch, values))
        if len(scores) != len(expected):
            raise InputError("Нет полного векторного индекса этого профиля. Обновите эмбеддинги.")
        return scores


def combine(query, ids, similarities, lexical):
    """RRF с постоянной 60. Дополнительная сортировка сохраняет точные имена."""
    semantic_order = sorted(range(len(ids)), key=lambda i: (-similarities[ids[i]], i))
    ranks = {i: rank for rank, i in enumerate(semantic_order, 1)}
    lexical_by_id = {item[2]: (rank, item) for rank, item in enumerate(lexical, 1)}
    result = []
    for i in semantic_order:
        priority, score = 0, None
        reasons = ()
        value = similarities[ids[i]]
        if query.mode == "hybrid":
            value = 1 / (60 + ranks[i])
            if i in lexical_by_id:
                rank, (tier, _, _, reasons, score) = lexical_by_id[i]
                value += 1 / (60 + rank)
                if query.rerank and tier <= 2:
                    priority = -3 + tier
            reasons = (*reasons, "Гибридный поиск (RRF)")
        if query.rerank:
            if query.mode == "semantic" and i in lexical_by_id:
                tier, _, _, matches, _ = lexical_by_id[i][1]
                if tier <= 2:
                    priority = -3 + tier
                    reasons = matches
            elif query.mode == "hybrid":
                value += similarities[ids[i]] / 100
            reasons = (*reasons, "Дополнительное ранжирование")
        result.append((priority, -value, i, (*reasons, "Семантическое сходство"), score))
    return sorted(result)
