from typing import List, Optional

import numpy as np


class FuzzyCMeans:
    """Нечёткие c-средние (алгоритм из п. 2.3.4 курсовой).

    Обозначения как в тексте: X (N x n) - матрица наблюдений, U (c x N) - матрица
    нечёткого разбиения, V (c x n) - центры кластеров, m - экспоненциальный вес,
    B - матрица нормы.

    Параметры
    ---------
    n_clusters : int
        Число кластеров c, не меньше 2.
    m : float
        Экспоненциальный вес, строго больше 1 (обычно 2).
    eps : float
        Параметр останова: алгоритм завершается, когда ||U(l) - U(l-1)|| < eps.
    max_iter : int
        Максимальное число итераций (защита от бесконечного цикла).
    B : np.ndarray | None, форма (n, n)
        Симметричная положительно определённая матрица нормы ||x||_B^2 = x^T B x.
        None означает единичную матрицу, то есть евклидову норму.
    random_state : int | None
        Зерно генератора для начальной матрицы U. None - без фиксации.

    Атрибуты (появляются после fit)
    --------------------------------
    centers_ : np.ndarray, форма (c, n)
        Центры кластеров V.
    U_ : np.ndarray, форма (c, N)
        Итоговая матрица нечёткого разбиения.
    n_iter_ : int
        Число выполненных итераций.
    converged_ : bool
        True, если остановка произошла по условию eps, а не по max_iter.
    objective_ : float
        Значение целевой функции (3) на итоговых U_ и centers_.
    history_ : list[float]
        Значение ||U(l) - U(l-1)|| на каждой итерации.
    labels_ : np.ndarray, форма (N,), int
        Чёткие метки: номер кластера с максимальной степенью принадлежности.
    """

    def __init__(
        self,
        n_clusters: int = 2,
        m: float = 2.0,
        eps: float = 1e-5,
        max_iter: int = 300,
        B: Optional[np.ndarray] = None,
        random_state: Optional[int] = None,
    ) -> None:
        if n_clusters < 2:
            raise ValueError("n_clusters должно быть не меньше 2")
        if m <= 1:
            raise ValueError("экспоненциальный вес m должен быть больше 1")
        self.n_clusters = n_clusters
        self.m = float(m)
        self.eps = eps
        self.max_iter = max_iter
        self.B = None if B is None else np.asarray(B, dtype=float)
        self.random_state = random_state

    def _init_partition(self, N: int, rng: np.random.Generator) -> np.ndarray:
        """Шаг 2: случайная матрица разбиения, удовлетворяющая условиям (1)-(2).

        Параметры
        ---------
        N : int
            Число объектов.
        rng : np.random.Generator
            Генератор случайных чисел.

        Возвращает
        ----------
        U : np.ndarray, форма (c, N)
            Матрица с положительными элементами; сумма каждого столбца равна 1.
        """
        U = rng.random((self.n_clusters, N)) + 1e-12      # строки ненулевые -> условие (1)
        return U / U.sum(axis=0, keepdims=True)            # столбцы суммируются в 1 -> условие (2)

    def _centers(self, X: np.ndarray, U: np.ndarray) -> np.ndarray:
        """Шаг 3: центры кластеров по формуле (4).

        Параметры
        ---------
        X : np.ndarray, форма (N, n)
            Матрица наблюдений.
        U : np.ndarray, форма (c, N)
            Текущая матрица разбиения.

        Возвращает
        ----------
        V : np.ndarray, форма (c, n)
            Средние объектов, взвешенные степенями принадлежности в степени m.
        """
        W = U ** self.m
        return (W @ X) / W.sum(axis=1, keepdims=True)

    def _distances(self, X: np.ndarray, V: np.ndarray) -> np.ndarray:
        """Шаг 4: расстояния от объектов до центров, формула (5).

        Параметры
        ---------
        X : np.ndarray, форма (N, n)
            Объекты.
        V : np.ndarray, форма (c, n)
            Центры (или любые другие точки, до которых считается расстояние).

        Возвращает
        ----------
        D : np.ndarray, форма (c, N)
            D[i, k] = ||x_k - v_i||_B.
        """
        diff = X[None, :, :] - V[:, None, :]               # (c, N, n)
        if self.B is None:
            d2 = np.einsum("ikj,ikj->ik", diff, diff)
        else:
            d2 = np.einsum("ikj,jl,ikl->ik", diff, self.B, diff)
        return np.sqrt(np.maximum(d2, 0.0))

    def _memberships(self, D: np.ndarray) -> np.ndarray:
        """Шаг 5: степени принадлежности по формуле (6).

        Параметры
        ---------
        D : np.ndarray, форма (c, N)
            Матрица расстояний из _distances.

        Возвращает
        ----------
        U : np.ndarray, форма (c, N)
            Новая матрица разбиения. Если объект совпал с центром (расстояние 0),
            вся его принадлежность отдаётся этому центру (при нескольких
            совпавших центрах делится поровну).
        """
        U = np.empty_like(D)
        zero = D == 0
        has_zero = zero.any(axis=0)
        regular = ~has_zero
        if regular.any():
            p = 2.0 / (self.m - 1.0)
            Dr = D[:, regular]
            ratio = (Dr[:, None, :] / Dr[None, :, :]) ** p  # ratio[i, j, k] = (d_ik / d_jk)^p
            U[:, regular] = 1.0 / ratio.sum(axis=1)
        if has_zero.any():
            Z = zero[:, has_zero].astype(float)
            U[:, has_zero] = Z / Z.sum(axis=0, keepdims=True)
        return U

    def fit(self, X: np.ndarray, U0: Optional[np.ndarray] = None) -> "FuzzyCMeans":
        """Выполнить кластеризацию: шаги 2-7 алгоритма.

        Параметры
        ---------
        X : np.ndarray, форма (N, n), float
            Матрица наблюдений: N объектов (пациентов), n признаков.
        U0 : np.ndarray | None, форма (c, N)
            Начальная матрица разбиения. None - генерируется случайно
            (с учётом random_state). Передавайте U0, чтобы сравнить результат
            с другой реализацией при одинаковом старте.

        Возвращает
        ----------
        self : FuzzyCMeans
            Обученный объект (заполнены centers_, U_, n_iter_, converged_,
            objective_, history_).

        Исключения
        ----------
        ValueError
            Если объектов меньше, чем кластеров, или форма U0 неверна.
        """
        X = np.asarray(X, dtype=float)
        N = X.shape[0]
        if N < self.n_clusters:
            raise ValueError("объектов меньше, чем кластеров")
        rng = np.random.default_rng(self.random_state)
        U = self._init_partition(N, rng) if U0 is None else np.array(U0, dtype=float)
        if U.shape != (self.n_clusters, N):
            raise ValueError(f"U0 должна иметь размер {(self.n_clusters, N)}, получено {U.shape}")

        self.history_: List[float] = []
        for it in range(1, self.max_iter + 1):
            V = self._centers(X, U)                         # шаг 3
            D = self._distances(X, V)                       # шаг 4
            U_new = self._memberships(D)                    # шаг 5
            delta = float(np.linalg.norm(U_new - U))        # шаг 6: ||U(l) - U(l-1)||
            U = U_new
            self.history_.append(delta)
            if delta < self.eps:
                break

        self.centers_: np.ndarray = V
        self.U_: np.ndarray = U
        self.n_iter_: int = it
        self.converged_: bool = bool(delta < self.eps)
        self.objective_: float = self.objective(X, U, V)
        return self

    def objective(self, X: np.ndarray, U: np.ndarray, V: np.ndarray) -> float:
        """Целевая функция (3): сумма mu^m * d^2 по всем кластерам и объектам.

        Параметры
        ---------
        X : np.ndarray, форма (N, n)
            Объекты.
        U : np.ndarray, форма (c, N)
            Матрица разбиения.
        V : np.ndarray, форма (c, n)
            Центры кластеров.

        Возвращает
        ----------
        J : float
            Значение критерия (меньше - лучше при фиксированном c).
        """
        D = self._distances(np.asarray(X, dtype=float), V)
        return float(np.sum((U ** self.m) * D ** 2))

    def xie_beni(
        self,
        X: np.ndarray,
        U: Optional[np.ndarray] = None,
        V: Optional[np.ndarray] = None,
    ) -> float:
        """Индекс Хие-Бени (7): компактность, делённая на разделимость.

        Параметры
        ---------
        X : np.ndarray, форма (N, n)
            Объекты, на которых обучена модель.
        U : np.ndarray | None, форма (c, N)
            Матрица разбиения. None - берётся U_ обученной модели.
        V : np.ndarray | None, форма (c, n)
            Центры. None - берутся centers_ обученной модели.

        Возвращает
        ----------
        XB : float
            Чем меньше, тем лучше: кластеры компактны и далеки друг от друга.
        """
        U = self.U_ if U is None else U
        V = self.centers_ if V is None else V
        X = np.asarray(X, dtype=float)
        J = self.objective(X, U, V)
        dV = self._distances(V, V)                          # попарные расстояния между центрами
        np.fill_diagonal(dV, np.inf)
        return float(J / (X.shape[0] * dV.min() ** 2))

    def memberships(self, X_new: np.ndarray) -> np.ndarray:
        """Степени принадлежности новых объектов при зафиксированных центрах.

        Параметры
        ---------
        X_new : np.ndarray, форма (M, n)
            Новые объекты в том же масштабе признаков, что и обучающие.

        Возвращает
        ----------
        U_new : np.ndarray, форма (c, M)
            Степени принадлежности по формуле (6); сумма каждого столбца равна 1.
        """
        D = self._distances(np.asarray(X_new, dtype=float), self.centers_)
        return self._memberships(D)

    @property
    def labels_(self) -> np.ndarray:
        """np.ndarray, форма (N,), int: кластер с максимальной степенью принадлежности."""
        return self.U_.argmax(axis=0)
