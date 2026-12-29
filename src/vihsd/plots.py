"""Bieu do tong hop ket qua thuc nghiem (chi so, khong co van ban)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


LABELS = ["CLEAN", "OFFENSIVE", "HATE"]
BLUE, ORANGE, GREEN, GREY = "#2f6db5", "#e07b28", "#3a9a5b", "#9aa0a6"

# Ten hien thi tren bieu do, giong ten trong cac bang cua bao cao.
# Tep CSV van giu ten goc trong ma nguon.
DISPLAY_NAMES = {
    "dummy_most_frequent": "Mô hình lớp đa số",
    "multinomial_nb_numpy": "MultinomialNB (NumPy)",
    "multinomial_nb_sklearn": "MultinomialNB (sklearn)",
    "complement_nb": "ComplementNB",
    "bernoulli_nb": "BernoulliNB",
    "logistic_regression": "Logistic Regression",
    "linear_svc": "Linear SVC",
    "voting_lr_svc_nb": "Voting (LR+SVC+NB)",
    "+threshold": " + ngưỡng",
    "Baseline lớp đa số": "Mô hình lớp đa số",
    " (combined)": "",
}
FEATURE_NAMES = {
    "word_basic": "n-gram từ,\nchuẩn hóa tối thiểu",
    "word": "n-gram từ",
    "char": "n-gram ký tự",
    "combined": "n-gram từ và ký tự",
}
CV_LABEL, VALIDATION_LABEL = "Grouped CV (tập huấn luyện)", "Tập kiểm định"


def display_name(text: str) -> str:
    """Doi ten mo hinh trong ma nguon sang ten dung trong bao cao."""
    for key, name in DISPLAY_NAMES.items():
        text = text.replace(key, name)
    return text


def _decimal_comma(axis, digits: int) -> None:
    """Ghi so tren truc theo kieu Viet: 0,65 thay cho 0.65."""
    axis.set_major_formatter(lambda value, _: f"{value:.{digits}f}".replace(".", ","))


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_feature_comparison(summary: pd.DataFrame, path: Path) -> None:
    """Macro F1 grouped CV theo bieu dien dac trung va mo hinh."""
    plt = _plt()
    part = summary[(summary["scheme"] == "stratified_group") & (summary["model"] != "dummy_most_frequent")]
    modes = list(dict.fromkeys(part["feature_mode"]))
    models = list(dict.fromkeys(part["model"]))
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, (model, color) in enumerate(zip(models, [GREY, BLUE, ORANGE, GREEN])):
        rows = part[part["model"] == model].set_index("feature_mode").loc[modes]
        x = np.arange(len(modes)) + (i - (len(models) - 1) / 2) * width
        ax.bar(x, rows["cv_macro_f1_mean"], width, yerr=rows["cv_macro_f1_std"], capsize=3,
               color=color, label=display_name(model))
    ax.set_xticks(np.arange(len(modes)), [FEATURE_NAMES.get(m, m) for m in modes])
    ax.set_ylabel("Macro F1 (trung bình ± độ lệch chuẩn)")
    _decimal_comma(ax.yaxis, 2)
    ax.set_title("So sánh biểu diễn đặc trưng (grouped CV trên tập huấn luyện)")
    low = max(0.0, float(part["cv_macro_f1_mean"].min()) - 0.1)
    ax.set_ylim(low, min(1.0, float(part["cv_macro_f1_mean"].max()) + 0.05))
    ax.legend(frameon=False, fontsize=8, ncol=3)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_model_comparison(cv_summary: pd.DataFrame, validation: pd.DataFrame, path: Path) -> None:
    """Grouped CV (mean ± std) va Validation Macro F1 cua tung mo hinh."""
    plt = _plt()
    grouped = cv_summary[cv_summary["scheme"] == "stratified_group"].set_index("model")
    order = validation.sort_values("validation_macro_f1")["model"].tolist()
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(order) + 1.5))
    ax.barh(y - 0.2, grouped.loc[order, "cv_macro_f1_mean"], 0.4,
            xerr=grouped.loc[order, "cv_macro_f1_std"], capsize=3, color=BLUE, label=CV_LABEL)
    ax.barh(y + 0.2, validation.set_index("model").loc[order, "validation_macro_f1"], 0.4,
            color=ORANGE, label=VALIDATION_LABEL)
    ax.set_yticks(y, [display_name(m) for m in order], fontsize=8)
    _decimal_comma(ax.xaxis, 1)
    ax.set_xlabel("Macro F1")
    ax.set_title("So sánh mô hình")
    ax.set_xlim(0, 1)
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_confusion(confusion: pd.DataFrame, split: str, path: Path, title: str) -> None:
    """Ma tran nham lan: so luong va ty le theo hang (recall tung lop)."""
    plt = _plt()
    part = confusion[confusion["split"] == split]
    matrix = part.pivot(index="true_label", columns="predicted_label", values="count").loc[LABELS, LABELS]
    counts = matrix.to_numpy()
    rates = counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{counts[i, j]}\n{rates[i, j]:.0%}", ha="center", va="center",
                    color="white" if rates[i, j] > 0.55 else "black", fontsize=9)
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Nhãn thật")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_before_after(validation: pd.DataFrame, baseline_models: list[str], final_model: str,
                      path: Path) -> None:
    """F1 tung lop tren Validation: cac mo hinh co so vs mo hinh duoc chon."""
    plt = _plt()
    table = validation.set_index("model")
    models = [m for m in baseline_models if m in table.index] + [final_model]
    columns = ["validation_f1_clean", "validation_f1_offensive", "validation_f1_hate", "validation_macro_f1"]
    names = ["CLEAN", "OFFENSIVE", "HATE", "Macro F1"]
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    palette = [GREY, "#c7c9cc", BLUE, ORANGE, GREEN]
    for i, model in enumerate(models):
        x = np.arange(len(names)) + (i - (len(models) - 1) / 2) * width
        ax.bar(x, table.loc[model, columns].astype(float), width, label=display_name(model),
               color=palette[i % len(palette)])
    ax.set_xticks(np.arange(len(names)), names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 trên tập kiểm định")
    _decimal_comma(ax.yaxis, 1)
    ax.set_title("Trước và sau cải tiến (tập kiểm định)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_learning_curve(curve: pd.DataFrame, path: Path, model: str) -> None:
    """Duong cong hoc tap: Macro F1 tren phan train va fold kiem dinh theo so mau."""
    plt = _plt()
    summary = curve.groupby("fraction").agg(
        rows=("train_rows", "mean"), train=("train_macro_f1", "mean"), train_sd=("train_macro_f1", "std"),
        cv=("cv_macro_f1", "mean"), cv_sd=("cv_macro_f1", "std")).reset_index()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for column, color, label in (("train", BLUE, "Phần huấn luyện của fold"), ("cv", ORANGE, "Fold kiểm định (grouped CV)")):
        ax.plot(summary["rows"], summary[column], "o-", color=color, label=label)
        ax.fill_between(summary["rows"], summary[column] - summary[f"{column}_sd"],
                        summary[column] + summary[f"{column}_sd"], color=color, alpha=0.15)
    ax.set_xlabel("Số bình luận huấn luyện")
    ax.set_ylabel("Macro F1")
    _decimal_comma(ax.yaxis, 1)
    ax.set_title(f"Đường cong học tập – {display_name(model)}")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_ablation(ablation: pd.DataFrame, path: Path) -> None:
    """Dong gop cua tung thay doi: grouped CV (mean ± std) va Validation."""
    plt = _plt()
    y = np.arange(len(ablation))[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(ablation) + 1.6))
    ax.barh(y + 0.2, ablation["grouped_cv_macro_f1_mean"], 0.4, xerr=ablation["grouped_cv_macro_f1_std"],
            capsize=3, color=BLUE, label=CV_LABEL)
    ax.barh(y - 0.2, ablation["validation_macro_f1"], 0.4, color=ORANGE, label=VALIDATION_LABEL)
    for yi, value in zip(y, ablation["validation_macro_f1"]):
        ax.text(value + 0.005, yi - 0.2, f"{value:.3f}".replace(".", ","), va="center", fontsize=8)
    ax.set_yticks(y, [display_name(s) for s in ablation["step"]], fontsize=8)
    _decimal_comma(ax.xaxis, 1)
    ax.set_xlabel("Macro F1")
    ax.set_xlim(0, 0.8)
    ax.set_title("Macro F1 khi thêm lần lượt từng thay đổi")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_stability(stability: pd.DataFrame, path: Path) -> None:
    """Phan bo Macro F1 qua 5 seed x 3 fold (grouped CV)."""
    plt = _plt()
    models = list(dict.fromkeys(stability["model"]))
    data = [stability.loc[stability["model"] == m, "cv_macro_f1"].to_numpy() for m in models]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.boxplot(data, showmeans=True)
    ax.set_xticks(range(1, len(models) + 1), [display_name(m) for m in models], fontsize=9)
    _decimal_comma(ax.yaxis, 2)
    ax.set_ylabel("Macro F1 (mỗi điểm = 1 fold)")
    ax.set_title("Độ ổn định qua 5 seed × 3 fold (grouped CV)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
