from typing import Any, Self

import numpy as np
import pandas as pd
import torch
from torch import nn


class _TabularEmbeddingNet(nn.Module):
    """Объединяет числовые признаки и эмбеддинги категорий в полносвязную сеть."""

    def __init__(
        self,
        num_features: int,
        cat_cardinalities: list[int],
        hidden_dims: list[int],
        dropout: float,
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList(
            [
                nn.Embedding(card + 1, min(16, max(2, (card + 1) // 2)))
                for card in cat_cardinalities
            ]
        )
        emb_total = sum(emb.embedding_dim for emb in self.embeddings)
        layers: list[nn.Module] = []
        in_dim = num_features + emb_total
        for dim in hidden_dims:
            layers.extend([nn.Linear(in_dim, dim), nn.LayerNorm(dim), nn.SiLU(), nn.Dropout(dropout)])
            in_dim = dim
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        """Выполняет прямой проход по числовым и категориальным входам."""
        parts = [x_num] if x_num.shape[1] > 0 else []
        if self.embeddings:
            parts.extend(emb(x_cat[:, idx]) for idx, emb in enumerate(self.embeddings))
        return self.mlp(torch.cat(parts, dim=1)).squeeze(-1)


class EntityEmbeddingRegressor:
    """Обучает PyTorch-модель с Entity Embeddings для табличной регрессии."""

    def __init__(
        self,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.2,
        lr: float = 3e-3,
        weight_decay: float = 1e-3,
        epochs: int = 250,
        batch_size: int = 64,
        patience: int = 25,
        random_state: int = 42,
    ) -> None:
        self.hidden_dims = hidden_dims or [128, 64]
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.random_state = random_state

    def _split_inputs(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Разделяет датафрейм на числовую матрицу и целочисленные индексы категорий."""
        num_arr = (
            X[self.num_cols_].to_numpy(dtype=np.float32)
            if self.num_cols_
            else np.zeros((len(X), 0), dtype=np.float32)
        )
        if self.cat_cols_:
            cat_arrays = [
                np.clip(X[col].cat.codes.to_numpy(dtype=np.int64) + 1, 0, card)
                for col, card in zip(self.cat_cols_, self.cat_cards_, strict=True)
            ]
            cat_arr = np.column_stack(cat_arrays)
        else:
            cat_arr = np.zeros((len(X), 0), dtype=np.int64)
        return num_arr, cat_arr

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        eval_set: tuple[pd.DataFrame, np.ndarray] | None = None,
    ) -> Self:
        """Обучает нейросеть с ранней остановкой по валидационному фолду."""
        torch.set_num_threads(1)
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        self.cat_cols_ = [
            col for col in X.columns if isinstance(X[col].dtype, pd.CategoricalDtype)
        ]
        self.num_cols_ = [col for col in X.columns if col not in self.cat_cols_]
        self.cat_cards_ = [len(X[col].cat.categories) for col in self.cat_cols_]
        self.y_mean_ = float(np.mean(y))

        x_num, x_cat = self._split_inputs(X)
        y_centered = np.asarray(y, dtype=np.float32) - self.y_mean_

        x_num_t = torch.from_numpy(x_num)
        x_cat_t = torch.from_numpy(x_cat)
        y_t = torch.from_numpy(y_centered)

        self.net_ = _TabularEmbeddingNet(
            num_features=len(self.num_cols_),
            cat_cardinalities=self.cat_cards_,
            hidden_dims=list(self.hidden_dims),
            dropout=self.dropout,
        )
        optimizer = torch.optim.AdamW(
            self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        loss_fn = nn.HuberLoss(delta=0.2)

        val_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if eval_set is not None:
            vx_num, vx_cat = self._split_inputs(eval_set[0])
            vy = np.asarray(eval_set[1], dtype=np.float32) - self.y_mean_
            val_tensors = (
                torch.from_numpy(vx_num),
                torch.from_numpy(vx_cat),
                torch.from_numpy(vy),
            )

        best_loss = float("inf")
        best_state: dict[str, Any] | None = None
        stale = 0
        n_rows = len(X)
        rng = np.random.default_rng(self.random_state)

        for _ in range(self.epochs):
            self.net_.train()
            order = rng.permutation(n_rows)
            for start in range(0, n_rows, self.batch_size):
                idx = order[start : start + self.batch_size]
                optimizer.zero_grad()
                pred = self.net_(x_num_t[idx], x_cat_t[idx])
                loss = loss_fn(pred, y_t[idx])
                loss.backward()
                optimizer.step()

            if val_tensors is not None:
                self.net_.eval()
                with torch.no_grad():
                    val_pred = self.net_(val_tensors[0], val_tensors[1])
                    val_loss = float(torch.sqrt(torch.mean((val_pred - val_tensors[2]) ** 2)))
                if val_loss < best_loss:
                    best_loss = val_loss
                    best_state = {k: v.detach().clone() for k, v in self.net_.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                    if stale >= self.patience:
                        break

        if best_state is not None:
            self.net_.load_state_dict(best_state)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Возвращает предсказания нейросети в лог-пространстве таргета."""
        x_num, x_cat = self._split_inputs(X)
        self.net_.eval()
        with torch.no_grad():
            preds = self.net_(torch.from_numpy(x_num), torch.from_numpy(x_cat)).numpy()
        return preds.astype(float) + self.y_mean_
