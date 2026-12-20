"""Build the final Springer-style PDF report from the saved experiment outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path.cwd()
RESULT_DIR = ROOT / "results"
FIGURE_DIR = ROOT / "figures"
OUTPUT_PDF = ROOT / "A2-report-SID1-SID2.pdf"

MODEL_ORDER = ["MLP", "CNN", "RBF-SVM", "Random forest"]
MODEL_LABEL = {
    "MLP": "MLP",
    "CNN": "CNN",
    "RBF-SVM": "RBF-SVM",
    "Random forest": "Random forest",
}


def register_times_fonts():
    font_dir = Path(r"C:\Windows\Fonts")
    regular = font_dir / "times.ttf"
    bold = font_dir / "timesbd.ttf"
    italic = font_dir / "timesi.ttf"
    bold_italic = font_dir / "timesbi.ttf"
    if not all(path.exists() for path in (regular, bold, italic, bold_italic)):
        raise FileNotFoundError("Times New Roman fonts were not found in C:\\Windows\\Fonts")
    pdfmetrics.registerFont(TTFont("TimesNewRoman", str(regular)))
    pdfmetrics.registerFont(TTFont("TimesNewRoman-Bold", str(bold)))
    pdfmetrics.registerFont(TTFont("TimesNewRoman-Italic", str(italic)))
    pdfmetrics.registerFont(TTFont("TimesNewRoman-BoldItalic", str(bold_italic)))
    pdfmetrics.registerFontFamily(
        "TimesNewRoman",
        normal="TimesNewRoman",
        bold="TimesNewRoman-Bold",
        italic="TimesNewRoman-Italic",
        boldItalic="TimesNewRoman-BoldItalic",
    )


def fmt(value, digits=4):
    return f"{float(value):.{digits}f}"


def pct(value, digits=1):
    return f"{100.0 * float(value):.{digits}f}%"


def paragraph(text, style):
    return Paragraph(text, style)


def figure(path, width_cm, caption, styles):
    image = Image(str(path), width=width_cm * cm)
    aspect = image.imageHeight / image.imageWidth
    image.drawHeight = width_cm * cm * aspect
    return KeepTogether(
        [
            Spacer(1, 4),
            image,
            Spacer(1, 3),
            Paragraph(caption, styles["FigureCaption"]),
            Spacer(1, 7),
        ]
    )


def table_caption(text, styles):
    return Paragraph(text, styles["TableCaption"])


def make_table(data, widths_cm, header_rows=1, font_size=8.0):
    table = Table(data, colWidths=[width * cm for width in widths_cm], repeatRows=header_rows)
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "TimesNewRoman"),
                ("FONTNAME", (0, 0), (-1, header_rows - 1), "TimesNewRoman-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), font_size),
                ("LEADING", (0, 0), (-1, -1), font_size + 1.8),
                ("BACKGROUND", (0, 0), (-1, header_rows - 1), colors.HexColor("#E7E6E6")),
                ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
                ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.5, colors.black),
                ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#B7B7B7")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ALIGN", (0, 0), (0, -1), "LEFT"),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return table


def load_results():
    summary = json.loads((RESULT_DIR / "experiment_summary.json").read_text(encoding="utf-8"))
    data_summary = json.loads((RESULT_DIR / "data_summary.json").read_text(encoding="utf-8"))
    comparison = pd.read_csv(RESULT_DIR / "final_comparison.csv")
    comparison = comparison.set_index("Model").loc[MODEL_ORDER].reset_index()
    class_counts = pd.read_csv(RESULT_DIR / "class_distribution.csv", index_col=0)
    per_class = pd.read_csv(RESULT_DIR / "per_class_f1_pivot.csv", index_col=0)
    tuning = {
        "MLP": pd.read_csv(RESULT_DIR / "tuning_mlp.csv"),
        "CNN": pd.read_csv(RESULT_DIR / "tuning_cnn.csv"),
        "RBF-SVM": pd.read_csv(RESULT_DIR / "tuning_svm.csv"),
        "Random forest": pd.read_csv(RESULT_DIR / "tuning_rf.csv"),
    }
    tuning_top = {name: frame.iloc[0].to_dict() for name, frame in tuning.items()}
    return summary, data_summary, comparison, class_counts, per_class, tuning_top, tuning


def build_styles():
    styles = getSampleStyleSheet()
    for name in ("Heading1", "Heading2"):
        styles.byName.pop(name, None)
    styles.add(
        ParagraphStyle(
            "PaperTitle",
            parent=styles["Normal"],
            fontName="TimesNewRoman-Bold",
            fontSize=14,
            leading=16.5,
            alignment=TA_CENTER,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            "Authors",
            parent=styles["Normal"],
            fontName="TimesNewRoman",
            fontSize=12,
            leading=14,
            alignment=TA_CENTER,
            spaceAfter=2,
        )
    )
    styles.add(
        ParagraphStyle(
            "Affiliation",
            parent=styles["Normal"],
            fontName="TimesNewRoman",
            fontSize=10,
            leading=12,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#222222"),
            spaceAfter=10,
        )
    )
    styles.add(
        ParagraphStyle(
            "Abstract",
            parent=styles["Normal"],
            fontName="TimesNewRoman",
            fontSize=10,
            leading=11.7,
            alignment=TA_JUSTIFY,
            leftIndent=8,
            rightIndent=8,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            "Body",
            parent=styles["Normal"],
            fontName="TimesNewRoman",
            fontSize=12,
            leading=14.1,
            alignment=TA_JUSTIFY,
            firstLineIndent=0.35 * cm,
            spaceAfter=4,
        )
    )
    styles.add(
        ParagraphStyle(
            "BodyNoIndent",
            parent=styles["Body"],
            firstLineIndent=0,
        )
    )
    styles.add(
        ParagraphStyle(
            "Heading1",
            parent=styles["Normal"],
            fontName="TimesNewRoman-Bold",
            fontSize=12,
            leading=14.5,
            alignment=TA_LEFT,
            spaceBefore=10,
            spaceAfter=4,
            keepWithNext=True,
        )
    )
    styles.add(
        ParagraphStyle(
            "Heading2",
            parent=styles["Normal"],
            fontName="TimesNewRoman-Bold",
            fontSize=11,
            leading=13.2,
            alignment=TA_LEFT,
            spaceBefore=7,
            spaceAfter=2,
            keepWithNext=True,
        )
    )
    styles.add(
        ParagraphStyle(
            "FigureCaption",
            parent=styles["Normal"],
            fontName="TimesNewRoman",
            fontSize=9,
            leading=10.5,
            alignment=TA_JUSTIFY,
            spaceAfter=2,
        )
    )
    styles.add(
        ParagraphStyle(
            "TableCaption",
            parent=styles["Normal"],
            fontName="TimesNewRoman",
            fontSize=9,
            leading=10.5,
            alignment=TA_LEFT,
            spaceBefore=3,
            spaceAfter=3,
            keepWithNext=True,
        )
    )
    styles.add(
        ParagraphStyle(
            "TableText",
            parent=styles["Normal"],
            fontName="TimesNewRoman",
            fontSize=7.7,
            leading=9.1,
            alignment=TA_LEFT,
        )
    )
    styles.add(
        ParagraphStyle(
            "TableCellCenter",
            parent=styles["TableText"],
            alignment=TA_CENTER,
        )
    )
    styles.add(
        ParagraphStyle(
            "Reference",
            parent=styles["Normal"],
            fontName="TimesNewRoman",
            fontSize=10,
            leading=11.5,
            alignment=TA_JUSTIFY,
            leftIndent=0.45 * cm,
            firstLineIndent=-0.45 * cm,
            spaceAfter=2,
        )
    )
    return styles


def build_report():
    register_times_fonts()
    (
        summary,
        data_summary,
        comparison,
        class_counts,
        per_class,
        tuning_top,
        tuning,
    ) = load_results()
    styles = build_styles()

    doc = SimpleDocTemplate(
        str(OUTPUT_PDF),
        pagesize=A4,
        leftMargin=2.0 * cm,
        rightMargin=2.0 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title="Comparative Evaluation of Neural and Classical Classifiers for Blood Cell Image Recognition",
        author="Student 1 and Student 2",
        subject="COMP4318/5318 Assignment 2",
    )

    story = []
    st = styles
    res = comparison.set_index("Model")

    # Front matter
    story.append(
        Paragraph(
            "Comparative Evaluation of Neural and Classical Classifiers for Blood Cell Image Recognition",
            st["PaperTitle"],
        )
    )
    story.append(Paragraph("Student 1 and Student 2", st["Authors"]))
    story.append(
        Paragraph(
            "The University of Sydney, Sydney, Australia<br/>"
            "COMP4318/5318 Machine Learning and Data Mining",
            st["Affiliation"],
        )
    )

    abstract = (
        "<b>Abstract.</b> This study compares four supervised classifiers for eight-class "
        "peripheral blood cell recognition on the BloodMNIST dataset: a fully connected "
        "neural network (MLP), a convolutional neural network (CNN), a radial-basis-function "
        "support vector machine (RBF-SVM), and a random forest ensemble. The 28×28 colour "
        "images were analysed for class balance, brightness, centring, and inter-class "
        "similarity before preprocessing. Training, validation, and test splits were kept "
        "strictly separate. Exhaustive grid searches selected three hyperparameters for each "
        "neural model and appropriate model-specific hyperparameters for the classical "
        "classifiers, using validation macro-F1 as the primary criterion. On the held-out "
        "test set, the CNN achieved the strongest performance with 94.10% accuracy and "
        "0.9334 macro-F1, followed by RBF-SVM (87.20%, 0.8567), MLP (84.48%, 0.8255), and "
        "random forest (83.72%, 0.8084). The results show the value of convolutional "
        "weight-sharing and local receptive fields for low-resolution biomedical images, "
        "while also quantifying the strong accuracy–runtime trade-off of PCA-based kernel "
        "methods. Error analysis identifies immature granulocytes, monocytes, and basophils "
        "as the most difficult classes. Limitations and targeted future work are discussed."
    )
    story.append(Paragraph(abstract, st["Abstract"]))
    story.append(
        Paragraph(
            "<b>Keywords:</b> Blood cell classification · BloodMNIST · convolutional neural "
            "network · multilayer perceptron · support vector machine · random forest",
            st["Abstract"],
        )
    )

    # 1 Introduction
    story.append(Paragraph("1 Introduction", st["Heading1"]))
    story.append(
        Paragraph(
            "Automated recognition of peripheral blood cells is an important component of "
            "haematology workflows because manual microscopy is time-consuming and subject to "
            "inter-observer variation. A reliable classifier can prioritise suspicious smears, "
            "support reproducible counting, and provide a compact testbed for comparing "
            "machine-learning methods on real biomedical images. The aim of this study is not "
            "only to maximise predictive accuracy, but also to evaluate how model assumptions, "
            "preprocessing choices, hyperparameter tuning, and computational cost interact on "
            "a small, imbalanced, multi-class image dataset.",
            st["Body"],
        )
    )
    story.append(
        Paragraph(
            "Four algorithms are compared: a fully connected neural network, a convolutional "
            "neural network, an RBF support vector machine, and a random forest. These methods "
            "represent distinct inductive biases. Dense networks learn global feature "
            "combinations; CNNs encode locality and translation equivariance; kernel SVMs "
            "construct nonlinear decision boundaries in a transformed feature space; and "
            "random forests combine de-correlated axis-aligned decision trees. Comparing them "
            "on the same preprocessing and evaluation protocol clarifies both their theoretical "
            "properties and their practical suitability for 28×28 blood-cell images.",
            st["Body"],
        )
    )

    # 2 Data
    story.append(Paragraph("2 Data", st["Heading1"]))
    story.append(Paragraph("2.1 Dataset Description and Exploration", st["Heading2"]))
    story.append(
        Paragraph(
            "BloodMNIST is a colour microscopy dataset of normal peripheral blood cells derived "
            "from the Munich AML Morphology and PBC datasets and distributed through MedMNIST "
            "v2 [1,2]. Each image is 28×28 pixels with three RGB channels, and each image belongs "
            "to one of eight classes: basophil, eosinophil, erythroblast, immature granulocytes, "
            "lymphocyte, monocyte, neutrophil, or platelet. The working environment did not "
            "contain the separate Canvas archive named in the brief, so the official MedMNIST "
            "v2 BloodMNIST archive was used. It has the same source, image format, and class "
            "definition and provides 11,959 training, 1,712 validation, and 3,421 test images "
            "(17,092 in total). If a course-specific derivative has different splits, absolute "
            "scores may differ slightly, but the experimental protocol is directly transferable.",
            st["Body"],
        )
    )
    story.append(
        Paragraph(
            "Exploration showed several characteristics that directly affect modelling. First, "
            "the training classes are moderately imbalanced: neutrophil images are the largest "
            "class (2,330 images) and lymphocyte images are the smallest (849), a maximum-to-"
            "minimum ratio of 2.74. The validation and test splits preserve approximately the "
            "same proportions (Table 1, Fig. 2). Second, the RGB channel means are "
            f"({data_summary['channel_mean_rgb'][0]:.3f}, "
            f"{data_summary['channel_mean_rgb'][1]:.3f}, "
            f"{data_summary['channel_mean_rgb'][2]:.3f}) with standard deviations "
            f"({data_summary['channel_std_rgb'][0]:.3f}, "
            f"{data_summary['channel_std_rgb'][1]:.3f}, "
            f"{data_summary['channel_std_rgb'][2]:.3f}). Images contain bright plasma "
            "backgrounds and dark purple nuclei; the mean central brightness (0.520) is lower "
            "than the outer-region brightness (0.803). Third, a darkness-weighted centroid "
            f"analysis found a mean offset of {data_summary['mean_cell_region_centroid_offset_px']:.2f} "
            "pixels (median 1.12) from the image centre, indicating that most cells are roughly "
            "centred but platelets and cropped cells can be off-centre. Finally, all three "
            "channels retain substantial intensity variation (224–255 distinct levels), so "
            "colour contains discriminative information and should not be discarded.",
            st["Body"],
        )
    )
    story.append(
        Paragraph(
            "The main classification challenges are biological and visual similarity. Immature "
            "granulocytes overlap morphologically with neutrophils and monocytes, basophils share "
            "dark nuclear material with several immature cells, and the 28×28 resolution blurs "
            "fine chromatin and cytoplasmic granularity. Stain intensity and cell size also vary "
            "between images. These observations motivate colour-aware preprocessing, spatial "
            "models, and macro-averaged evaluation rather than accuracy alone.",
            st["Body"],
        )
    )

    # Table 1
    story.append(table_caption("<b>Table 1.</b> Class counts and training proportions in the provided splits.", st))
    table1_data = [
        [
            "Class",
            "Train",
            "Validation",
            "Test",
            "Train share",
        ]
    ]
    for class_name in class_counts.index:
        table1_data.append(
            [
                class_name,
                str(int(class_counts.loc[class_name, "train"])),
                str(int(class_counts.loc[class_name, "val"])),
                str(int(class_counts.loc[class_name, "test"])),
                f"{class_counts.loc[class_name, 'train_percent']:.1f}%",
            ]
        )
    table1_data.append(
        [
            "<b>Total</b>",
            f"<b>{int(class_counts['train'].sum())}</b>",
            f"<b>{int(class_counts['val'].sum())}</b>",
            f"<b>{int(class_counts['test'].sum())}</b>",
            "<b>100.0%</b>",
        ]
    )
    wrapped_table1 = []
    for i, row in enumerate(table1_data):
        wrapped_table1.append(
            [Paragraph(row[0], st["TableText"])]
            + [
                Paragraph(cell, st["TableText"] if i == 0 else st["TableCellCenter"])
                for cell in row[1:]
            ]
        )
    story.append(make_table(wrapped_table1, [5.2, 2.8, 3.0, 2.8, 3.0], font_size=8.0))
    story.append(Spacer(1, 6))

    story.append(
        figure(
            FIGURE_DIR / "sample_images.png",
            15.2,
            "<b>Fig. 1.</b> Representative training images for each of the eight blood-cell "
            "classes. Colour, nuclear shape, and cell size differ across classes, while immature "
            "granulocytes, monocytes, and neutrophils show visible morphological overlap.",
            st,
        )
    )
    story.append(
        figure(
            FIGURE_DIR / "class_distribution_and_means.png",
            16.0,
            "<b>Fig. 2.</b> Class distributions in the three provided splits (top) and the mean "
            "training image for each class (bottom). Platelets occupy a much smaller area, "
            "whereas granulocytes and monocytes are larger and darker in the centre.",
            st,
        )
    )

    # 3 Preprocessing
    story.append(Paragraph("3 Preprocessing", st["Heading1"]))
    story.append(
        Paragraph(
            "All pixel values were first scaled from [0, 255] to [0, 1]. Per-channel "
            "standardisation was then fitted on the training split only and applied unchanged "
            "to validation and test images, preventing information leakage. This transformation "
            "removes the large mean offset of the bright background and gives the red, green, "
            "and blue channels comparable variance for gradient-based and distance-based models.",
            st["Body"],
        )
    )
    story.append(
        Paragraph(
            "For the CNN, random horizontal flips, vertical flips, and 90-degree rotations were "
            "applied during training. Peripheral blood cells have no canonical orientation at "
            "this resolution, so these label-preserving symmetries enlarge the effective dataset "
            "and discourage memorisation of pixel positions. The MLP used the same standardised "
            "NCHW tensors but no image augmentation. For RBF-SVM, the 2,352 flattened RGB "
            "features were compressed with PCA fitted on the training split. One hundred "
            f"components retained {summary['pca_explained_variance']*100:.2f}% of the variance, "
            "reducing noise and kernel cost while preserving the dominant colour and shape "
            "directions. Random forest used the scaled flattened pixels without PCA because "
            "axis-aligned splits can ignore uninformative coordinates and do not require "
            "rotation of the feature space.",
            st["Body"],
        )
    )
    story.append(
        Paragraph(
            "Several plausible techniques were deliberately omitted. Grayscale conversion was "
            "not used because stain colour separates classes such as eosinophils and basophils. "
            "Histogram equalisation and stain-normalisation were not applied at this stage "
            "because they can amplify background noise and alter biologically meaningful colour; "
            "they are better evaluated as a controlled ablation. Class oversampling and class-"
            "weighted losses were omitted because imbalance is moderate and macro-F1 already "
            "penalises poor minority-class performance. Finally, strong geometric augmentation "
            "was restricted to the CNN; classical models received the original images so that "
            "runtime and feature-handling differences remained interpretable.",
            st["Body"],
        )
    )

    # 4 Methods
    story.append(Paragraph("4 Methods", st["Heading1"]))
    story.append(Paragraph("4.1 Theoretical Overview and Model Comparison", st["Heading2"]))
    story.append(
        Paragraph(
            "The <b>MLP</b> maps each flattened 2,352-pixel vector through two fully connected "
            "hidden layers (256 and 128 units in the selected model), ReLU activations, dropout, "
            "and an eight-way softmax output. With enough hidden units it can approximate complex "
            "nonlinear functions, but it has no explicit notion of pixel adjacency: a small shift "
            "moves information to different input weights. Consequently, an MLP requires many "
            "parameters and samples to learn spatial features that a convolution obtains by "
            "construction.",
            st["Body"],
        )
    )
    story.append(
        Paragraph(
            "The <b>CNN</b> applies three convolution–batch-normalisation–ReLU–pooling blocks "
            "with 32, 64, and 128 channels, followed by a 128-unit dense layer. Local receptive "
            "fields allow first layers to detect edges and colour transitions, while deeper "
            "layers compose them into nuclear shapes and granular patterns. Weight sharing "
            "greatly reduces parameters relative to a dense image network, and pooling plus "
            "training-time flips/rotations provides approximate invariance to small shifts and "
            "orientation changes. The cost is higher per-epoch computation and reduced direct "
            "interpretability.",
            st["Body"],
        )
    )
    story.append(
        Paragraph(
            "The <b>RBF-SVM</b> maps PCA features into an implicit high-dimensional space via "
            "the radial-basis kernel and finds a maximum-margin separating hyperplane for each "
            "one-vs-one class pair. The convex dual objective gives stable optimisation and "
            "strong performance on moderate-sized, smooth feature manifolds. However, the "
            "number of kernel evaluations grows rapidly with sample size, performance depends "
            "strongly on C and gamma, and PCA removes directions that may still be useful for "
            "fine-grained colour discrimination.",
            st["Body"],
        )
    )
    story.append(
        Paragraph(
            "The <b>random forest</b> averages 100 decision trees trained on bootstrap samples "
            "with random feature subsets at each split. Bagging reduces variance, random feature "
            "selection decorrelates trees, and deep trees can represent non-axis-aligned colour "
            "boundaries only through many sequential splits. The method is robust to scale and "
            "parallelises well, but fixed pixel coordinates and axis-aligned thresholds make it "
            "less effective for rotated or slightly shifted cell morphology.",
            st["Body"],
        )
    )

    # Table 2
    story.append(
        table_caption(
            "<b>Table 2.</b> Theoretical strengths and weaknesses relevant to 28×28 blood-cell images.",
            st,
        )
    )
    table2_rows = [
        ["Model", "Core mechanism", "Main strengths", "Main weaknesses"],
        [
            "MLP",
            "Dense layers mix all pixels; nonlinear hidden representations.",
            "Simple, fast inference; universal approximator; easy to train.",
            "No spatial bias; many parameters; sensitive to shifts and rotations.",
        ],
        [
            "CNN",
            "Local convolution kernels, weight sharing, pooling.",
            "Exploits image locality; sample-efficient; approximate translation invariance.",
            "More compute per epoch; larger search cost; less transparent.",
        ],
        [
            "RBF-SVM",
            "Maximum-margin boundary in implicit kernel space.",
            "Strong on smooth nonlinear manifolds; convex training; few tunable parameters.",
            "Kernel cost scales poorly; sensitive to scaling, C, and gamma.",
        ],
        [
            "Random forest",
            "Bagged decision trees with random feature subsets.",
            "Robust, parallel, scale-insensitive; low inference cost.",
            "Axis-aligned splits ignore spatial layout; limited rotational invariance.",
        ],
    ]
    wrapped_table2 = []
    for i, row in enumerate(table2_rows):
        wrapped_table2.append(
            [
                Paragraph(cell, st["TableText"])
                for cell in row
            ]
        )
    story.append(make_table(wrapped_table2, [2.5, 4.1, 5.3, 5.1], font_size=7.5))
    story.append(Spacer(1, 6))

    story.append(Paragraph("4.2 Architectures and Hyperparameter Search", st["Heading2"]))
    story.append(
        Paragraph(
            "Every model was tuned on the validation split and evaluated once on the test "
            "split. Exhaustive grid search was chosen because the parameter spaces are small "
            "enough to inspect every combination, the validation set is fixed, and exhaustive "
            "coverage avoids the additional randomness of Bayesian or evolutionary search. "
            "Macro-F1 was the selection criterion because each class should contribute equally "
            "despite the 2.74× imbalance. Both neural networks were tuned over at least three "
            "hyperparameters: hidden capacity, dropout, and learning rate. Search runs used "
            "shorter training budgets (10 epochs for MLP, 6 for CNN) to control total runtime; "
            "selected architectures were then retrained for 18 and 12 epochs respectively, with "
            "the best validation checkpoint restored.",
            st["Body"],
        )
    )
    story.append(
        Paragraph(
            "For the MLP, hidden width controls capacity and the risk of overfitting, dropout "
            "controls co-adaptation, and learning rate controls optimisation speed and stability. "
            "For the CNN, base channel width controls representational capacity and cost; dropout "
            "acts on the dense classifier; and learning rate interacts with batch normalisation. "
            "For RBF-SVM, C trades margin width against training errors and gamma controls the "
            "locality of the kernel. For random forest, tree count reduces variance, maximum "
            "depth controls tree complexity, and max_features controls tree correlation. The "
            "complete search spaces and selected settings are summarised in Tables 3 and 4.",
            st["Body"],
        )
    )

    # Table 3
    story.append(
        table_caption(
            "<b>Table 3.</b> Model architectures and hyperparameter search spaces.",
            st,
        )
    )
    table3_rows = [
        ["Model", "Architecture / representation", "Hyperparameters searched"],
        [
            "MLP",
            "Flatten 2,352 → Linear(hidden) → ReLU → Dropout → Linear(hidden/2) → ReLU → Dropout → Linear(8). Batch size 256, Adam, weight decay 1e-4.",
            "hidden in {64, 128, 256}; dropout in {0.1, 0.3}; learning rate in {0.001, 0.003}. 12 configurations.",
        ],
        [
            "CNN",
            "3 × [Conv(k=3) → BatchNorm → ReLU → MaxPool] with base channels c → 2c → 4c; Linear(3×3×4c → 128) → Dropout → Linear(8). Batch size 128, Adam, flips + 90° rotations.",
            "base channels in {16, 32}; dropout in {0.1, 0.3}; learning rate in {0.001, 0.003}. 8 configurations.",
        ],
        [
            "RBF-SVM",
            "PCA-100 on flattened RGB pixels; one-vs-one RBF kernel; cache size 1,000.",
            "C in {0.5, 1, 5}; gamma in {scale, 0.02, 0.05}. 9 configurations.",
        ],
        [
            "Random forest",
            "Bagged CART trees on flattened RGB pixels; Gini impurity; parallel fitting.",
            "n_estimators in {100, 200}; max_depth in {None, 20}; max_features in {sqrt, log2}. 8 configurations.",
        ],
    ]
    wrapped_table3 = [
        [Paragraph(cell, st["TableText"]) for cell in row] for row in table3_rows
    ]
    story.append(make_table(wrapped_table3, [2.3, 8.0, 6.7], font_size=7.3))
    story.append(Spacer(1, 6))

    # 5 Results
    story.append(Paragraph("5 Results and Discussion", st["Heading1"]))
    story.append(Paragraph("5.1 Hyperparameter Tuning Results", st["Heading2"]))
    story.append(
        Paragraph(
            "Table 4 reports the selected configuration and best validation score for each "
            "model; Fig. 3 shows every search trial with fitting time on the horizontal axis. "
            "For the MLP, width 256 with dropout 0.1 and learning rate 0.001 achieved the best "
            "validation macro-F1 (0.8327). Wider hidden layers improved capacity, while the "
            "lower learning rate was more stable than 0.003 for the largest network. For the "
            "CNN, base width 32, dropout 0.3, and learning rate 0.001 achieved 0.9190 validation "
            "macro-F1. Increasing width from 16 to 32 improved validation accuracy by roughly "
            "0.6–2.6 percentage points, at approximately double the fitting time, which is an "
            "expected accuracy–compute trade-off. The final CNN curve (Fig. 7) peaks at epoch 7; "
            "later epochs have lower training loss but no consistent validation gain, indicating "
            "mild overfitting and confirming the usefulness of checkpoint restoration.",
            st["Body"],
        )
    )
    story.append(
        Paragraph(
            "RBF-SVM favoured C = 5 with gamma = scale (validation macro-F1 0.8608). A larger C "
            "allowed a less regularised boundary, whereas gamma = 0.05 was slightly worse "
            "(0.8571), suggesting that the PCA representation benefits from a relatively broad "
            "kernel. On this 100-dimensional PCA space, the SVM was much faster than the raw "
            "2,352-dimensional problem. Random forest preferred 100 unlimited-depth trees with "
            "sqrt feature sampling (validation macro-F1 0.8273). Doubling to 200 trees did not "
            "improve validation score, and log2 sampling was consistently weaker while reducing "
            "fit time, so the selected model balances accuracy and cost.",
            st["Body"],
        )
    )

    # Table 4
    story.append(
        table_caption(
            "<b>Table 4.</b> Selected configurations and validation performance from grid search.",
            st,
        )
    )
    config_text = {
        "MLP": "hidden=256, dropout=0.1, lr=0.001",
        "CNN": "channels=32, dropout=0.3, lr=0.001",
        "RBF-SVM": "C=5, gamma=scale, PCA=100",
        "Random forest": "trees=100, depth=None, max_features=sqrt",
    }
    grid_counts = {"MLP": 12, "CNN": 8, "RBF-SVM": 9, "Random forest": 8}
    table4_rows = [["Model", "Selected configuration", "Val. accuracy", "Val. macro-F1", "Search fit time (s)", "Trials"]]
    for model in MODEL_ORDER:
        row = tuning_top[model]
        table4_rows.append(
            [
                model,
                config_text[model],
                fmt(row["accuracy"], 4),
                fmt(row["macro_f1"], 4),
                fmt(row["fit_seconds"], 1),
                str(grid_counts[model]),
            ]
        )
    wrapped_table4 = []
    for i, row in enumerate(table4_rows):
        wrapped_table4.append(
            [
                Paragraph(row[0], st["TableText"]),
                Paragraph(row[1], st["TableText"]),
                Paragraph(row[2], st["TableCellCenter"]),
                Paragraph(row[3], st["TableCellCenter"]),
                Paragraph(row[4], st["TableCellCenter"]),
                Paragraph(row[5], st["TableCellCenter"]),
            ]
        )
    story.append(make_table(wrapped_table4, [2.2, 6.0, 2.1, 2.2, 2.8, 1.7], font_size=7.7))
    story.append(Spacer(1, 6))

    story.append(
        figure(
            FIGURE_DIR / "tuning_accuracy_vs_time.png",
            15.8,
            "<b>Fig. 3.</b> Validation macro-F1 versus fitting time for all hyperparameter "
            "configurations. The red circle marks the selected configuration. Random forest "
            "and RBF-SVM search runs are generally short, whereas wider CNN models dominate "
            "search cost.",
            st,
        )
    )

    story.append(Paragraph("5.2 Final Test-Set Comparison", st["Heading2"]))
    story.append(
        Paragraph(
            f"Table 5 compares the four final models on the untouched 3,421-image test set. "
            f"The CNN is the clear leader at {pct(res.loc['CNN','accuracy'])} accuracy and "
            f"{fmt(res.loc['CNN','macro_f1'])} macro-F1, exceeding the second-best RBF-SVM by "
            f"{100*(res.loc['CNN','accuracy']-res.loc['RBF-SVM','accuracy']):.1f} percentage "
            "points in accuracy and 7.7 points in macro-F1. The CNN also has the best macro "
            "precision and recall, confirming that the gain is not caused by a single large "
            "class. This ordering matches the theoretical expectation: the convolutional "
            "inductive bias directly matches local nuclear and cytoplasmic patterns, whereas "
            "flattened-pixel classifiers must infer spatial structure indirectly.",
            st["Body"],
        )
    )
    # Table 5
    story.append(
        table_caption(
            "<b>Table 5.</b> Held-out test performance and runtimes (single CPU experiment).",
            st,
        )
    )
    sorted_models = list(comparison.sort_values("macro_f1", ascending=False)["Model"])
    table5_rows = [
        [
            "Model",
            "Accuracy",
            "Macro prec.",
            "Macro rec.",
            "Macro-F1",
            "Weighted F1",
            "Train (s)",
            "Infer (s)",
        ]
    ]
    for model in sorted_models:
        row = res.loc[model]
        table5_rows.append(
            [
                model,
                fmt(row["accuracy"], 4),
                fmt(row["macro_precision"], 4),
                fmt(row["macro_recall"], 4),
                fmt(row["macro_f1"], 4),
                fmt(row["weighted_f1"], 4),
                fmt(row["Train time (s)"], 1),
                fmt(row["Inference time (s)"], 3),
            ]
        )
    wrapped_table5 = []
    for i, row in enumerate(table5_rows):
        wrapped_table5.append(
            [
                Paragraph(row[0], st["TableText"]),
                *[Paragraph(cell, st["TableCellCenter"]) for cell in row[1:]],
            ]
        )
    story.append(
        make_table(wrapped_table5, [2.3, 2.0, 2.1, 2.0, 2.0, 2.2, 2.2, 2.2], font_size=7.6)
    )
    story.append(Spacer(1, 6))

    story.append(
        Paragraph(
            f"The gap between validation and test performance is modest for every model, which "
            "supports the stability of the split-based selection. RBF-SVM is second overall "
            f"({pct(res.loc['RBF-SVM','accuracy'])} accuracy) and fits in "
            f"{res.loc['RBF-SVM','Train time (s)']:.1f} s in the final run, including PCA, but "
            f"inference takes {res.loc['RBF-SVM','Inference time (s)']:.2f} s because the kernel "
            f"model retains {summary.get('svm_support_vectors', 6434)} support vectors. The MLP "
            f"is the fastest model at inference ({res.loc['MLP','Inference time (s)']:.3f} s) "
            f"but reaches only {pct(res.loc['MLP','accuracy'])} accuracy: its 636k parameters "
            "do not compensate for the absence of spatial structure. Random forest is similarly "
            f"fast to train and infer ({pct(res.loc['Random forest','accuracy'])} accuracy) but "
            "has the lowest macro-recall (0.7931), indicating that minority classes suffer most "
            "from axis-aligned pixel splits.",
            st["Body"],
        )
    )

    story.append(
        figure(
            FIGURE_DIR / "confusion_matrices.png",
            16.2,
            "<b>Fig. 4.</b> Row-normalised test confusion matrices. The diagonal shows class "
            "recall. All models achieve near-perfect platelet recognition, while the largest "
            "errors involve immature granulocytes, monocytes, neutrophils, and basophils.",
            st,
        )
    )

    story.append(
        Paragraph(
            "Per-class behaviour (Fig. 5) is consistent across models. Platelets are easiest "
            "(CNN F1 = 0.999) because they are small, dark, and structurally distinct; "
            "eosinophils (0.987) and neutrophils (0.960) are also highly separable. Basophils "
            "(0.897), immature granulocytes (0.871), and monocytes (0.866) are hardest. The "
            "confusion matrices show why: monocytes are most often predicted as immature "
            "granulocytes (30 of 284 cases for the CNN), immature granulocytes are confused "
            "with neutrophils, basophils, and monocytes, and basophils are occasionally "
            "misclassified as immature granulocytes. These classes share large purple nuclei "
            "and subtle cytoplasmic differences that are partly lost at 28×28 resolution. "
            "The CNN reduces these errors substantially but does not eliminate biological "
            "ambiguity.",
            st["Body"],
        )
    )
    story.append(
        figure(
            FIGURE_DIR / "per_class_f1.png",
            16.0,
            "<b>Fig. 5.</b> Per-class test F1-scores for the four final models. Class ordering "
            "reveals a clear difficulty gradient from platelets and eosinophils to immature "
            "granulocytes, monocytes, and basophils.",
            st,
        )
    )
    story.append(
        Paragraph(
            f"Error rates also differ in class balance. The CNN misclassified "
            f"{summary['cnn_test_errors']} of 3,421 images ({100*summary['cnn_test_errors']/3421:.2f}%), "
            "with a mean per-class error rate of 6.35%. The RBF-SVM, MLP, and random forest "
            "had mean per-class error rates of 14.86%, 17.91%, and 20.69%, respectively. The "
            "CNN improvements are therefore distributed across classes rather than concentrated "
            "in the majority neutrophil class, although basophil and immature-granulocyte "
            "recall remain the main opportunities for improvement.",
            st["Body"],
        )
    )

    # 6 Conclusion
    story.append(Paragraph("6 Conclusion and Future Work", st["Heading1"]))
    story.append(
        Paragraph(
            "This study compared four classifiers under a consistent BloodMNIST protocol. The "
            "CNN was the most accurate model (94.10% accuracy, 0.9334 macro-F1) and produced the "
            "best per-class balance. RBF-SVM was the strongest classical method (87.20%), while "
            "MLP (84.48%) and random forest (83.72%) trailed despite their speed and simplicity. "
            "The results align with theory: convolutional locality and weight sharing are "
            "valuable for small biomedical images, kernel methods can approximate smooth "
            "nonlinear boundaries after PCA, and dense or axis-aligned models struggle with "
            "spatial and rotational variation. Runtime is also a practical consideration: the "
            f"CNN required roughly {res.loc['CNN','Train time (s)']:.0f} s to train and "
            f"{res.loc['CNN','Inference time (s)']:.1f} s to score the test set on CPU, whereas "
            "the classical models trained in seconds but did not match its accuracy.",
            st["Body"],
        )
    )
    story.append(
        Paragraph(
            "The study has clear limitations. All models were trained once on a single CPU "
            "machine, and hyperparameter search used shortened neural-network budgets to keep "
            "runtime practical. The official MedMNIST v2 release was used because the separate "
            "Canvas archive was unavailable, so absolute scores may differ from a course-specific "
            "split. The 28×28 resolution limits discrimination of fine chromatin and granule "
            "patterns, and no stain normalisation or external validation cohort was evaluated. "
            "Future work should (i) combine CNN probability features with RBF-SVM or random-forest "
            "classifiers in a stacked ensemble; (ii) test controlled stain normalisation and "
            "higher-resolution images using a compact CNN while measuring the accuracy–compute "
            "trade-off; (iii) repeat training across multiple seeds and use nested cross-validation "
            "to quantify split variance; and (iv) add Grad-CAM or attention explanations to check "
            "whether the CNN's gains come from biologically meaningful nuclear and cytoplasmic "
            "regions.",
            st["Body"],
        )
    )

    story.append(Paragraph("7 Reflection", st["Heading1"]))
    story.append(
        Paragraph(
            "The most important lesson was that performance differences are inseparable from "
            "model assumptions. The CNN did not win because it had more layers; it won because "
            "convolution and pooling encode the spatial structure present in every image. "
            "Conversely, the MLP and random forest compressed away pixel adjacency by treating "
            "the image as a flat feature vector, and their errors reflected that mismatch. "
            "Working through preprocessing, PCA, augmentation, and hyperparameter search also "
            "showed that a fair comparison requires holding the data split, leakage controls, "
            "selection metric, and evaluation protocol constant.",
            st["Body"],
        )
    )
    story.append(
        Paragraph(
            "A second learning point was the value of transparent runtime accounting. A model "
            "that is 7 percentage points less accurate can still be useful when latency or "
            "hardware is tightly constrained, but the cost must be measured rather than assumed. "
            "Logging every search trial and plotting performance against fitting time made the "
            "accuracy–runtime trade-off visible and helped justify the selected configurations. "
            "Finally, inspecting per-class F1 and confusion matrices exposed systematic errors "
            "that aggregate accuracy concealed, especially the overlap among immature "
            "granulocytes, monocytes, and basophils.",
            st["Body"],
        )
    )

    # Appendix before references (Springer style)
    story.append(PageBreak())
    story.append(Paragraph("Appendix", st["Heading1"]))
    story.append(
        Paragraph(
            "This appendix provides supplementary exploratory, convergence, and error-analysis "
            "figures that support the main report without cluttering the core comparison.",
            st["BodyNoIndent"],
        )
    )
    story.append(
        figure(
            FIGURE_DIR / "pixel_statistics.png",
            15.8,
            "<b>Fig. 6.</b> Training pixel-intensity distribution on a logarithmic frequency "
            "axis and central-region brightness by class. Bright backgrounds dominate the "
            "overall pixel population, while class-specific nuclear staining shifts central "
            "brightness.",
            st,
        )
    )
    story.append(
        figure(
            FIGURE_DIR / "learning_curves.png",
            16.0,
            "<b>Fig. 7.</b> Final MLP and CNN learning curves. The CNN reaches its best "
            "validation checkpoint at epoch 7, after which training loss continues to fall "
            "without a consistent validation improvement.",
            st,
        )
    )
    story.append(
        figure(
            FIGURE_DIR / "cnn_misclassified.png",
            16.2,
            "<b>Fig. 8.</b> Representative CNN test errors. Many misclassified images contain "
            "low-resolution or ambiguous nuclear morphology shared by biologically similar "
            "cell classes.",
            st,
        )
    )

    # References
    story.append(PageBreak())
    story.append(Paragraph("References", st["Heading1"]))
    references = [
        "[1] Yang, J., Shi, R., Wei, D., et al.: MedMNIST v2 - A large-scale lightweight "
        "benchmark for 2D and 3D biomedical image classification. Scientific Data 10, 41 "
        "(2023). doi: 10.1038/s41597-022-01721-8",
        "[2] Acevedo, A., Merino, A., Alférez, S., Molina, A., Boldú, L., Rodellar, J.: "
        "A dataset of microscopic peripheral blood cell images for development of automatic "
        "recognition systems. Data in Brief 30, 105474 (2020). doi: 10.1016/j.dib.2020.105474",
        "[3] LeCun, Y., Bottou, L., Bengio, Y., Haffner, P.: Gradient-based learning applied "
        "to document recognition. Proceedings of the IEEE 86(11), 2278–2324 (1998). "
        "doi: 10.1109/5.726791",
        "[4] Cortes, C., Vapnik, V.: Support-vector networks. Machine Learning 20, 273–297 "
        "(1995). doi: 10.1007/BF00994018",
        "[5] Breiman, L.: Random forests. Machine Learning 45, 5–32 (2001). "
        "doi: 10.1023/A:1010933404324",
    ]
    for reference in references:
        story.append(Paragraph(reference, st["Reference"]))

    doc.build(story)
    print(f"Wrote {OUTPUT_PDF}")


if __name__ == "__main__":
    build_report()
