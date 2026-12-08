// Builds CS473_Project_Part2_Report.docx. Every number comes from
// experiments/results/report/ (report_tables.py, error_analysis.py,
// manipulation.py, figures.py) or the Gradescope output of the final submission.
// Usage: cd report && node build_report.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun,
  AlignmentType, HeadingLevel, LevelFormat, WidthType, ShadingType, BorderStyle,
} = require("docx");

const FONT = "Calibri";
const PAGE_W = 9360; // 8.5in - 2 x 1in margins, in DXA

// ---------------------------------------------------------------- text helpers
// "**bold**" and "`code`" inside a string become formatted runs
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ ...base, text: t.slice(2, -2), bold: true }));
    else out.push(new TextRun({ text: t.slice(1, -1), font: "Consolas", size: base.size ? base.size - 2 : 20 }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}
const P = (text, opts = {}) => new Paragraph({ children: runs(text), spacing: { after: 100 }, ...opts });
const H1 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(text)] });
const H2 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(text)] });
const B = (text) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, children: runs(text),
  spacing: { after: 40 } });
const N = (text) => new Paragraph({ numbering: { reference: "numbers", level: 0 }, children: runs(text),
  spacing: { after: 40 } });
const caption = (label, text) => new Paragraph({
  children: [new TextRun({ text: label + " ", bold: true, size: 20 }), ...runs(text, { size: 20 })],
  spacing: { before: 60, after: 80 }, keepNext: true,
});

// ---------------------------------------------------------------- tables
const GRID = "BFBFBF";
const border = { style: BorderStyle.SINGLE, size: 4, color: GRID };
const borders = { top: border, bottom: border, left: border, right: border };

function cell(text, width, { header = false, align = AlignmentType.LEFT, shade = null } = {}) {
  return new TableCell({
    width: { size: width, type: WidthType.DXA },
    borders,
    shading: header ? { fill: "EDEDED", type: ShadingType.CLEAR, color: "auto" }
      : shade ? { fill: shade, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 30, bottom: 30, left: 70, right: 70 },
    children: [new Paragraph({ alignment: align, children: text === "" ? [new TextRun({ text: "", size: 18 })]
      : runs(String(text), header ? { size: 18, bold: true } : { size: 18 }) })],
  });
}

// widths in DXA; numeric columns (all but the first `textCols`) right-aligned
function table(headers, rows, widths, { textCols = 1, highlight = [] } = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const mk = (vals, header, rowIdx) => new TableRow({
    tableHeader: header,
    cantSplit: true,
    children: vals.map((v, i) => cell(v, widths[i], {
      header,
      align: i < textCols ? AlignmentType.LEFT : AlignmentType.RIGHT,
      shade: !header && highlight.includes(rowIdx) ? "F3F7FC" : null,
    })),
  });
  return new Table({
    width: { size: total, type: WidthType.DXA },
    columnWidths: widths,
    rows: [mk(headers, true, -1), ...rows.map((r, i) => mk(r, false, i))],
  });
}
const spacer = () => new Paragraph({ children: [], spacing: { after: 60 } });

// ---------------------------------------------------------------- content
const FIG = path.join(__dirname, "..", "experiments", "results", "report", "fig_pred_vs_true.png");

const children = [
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("CS473 Project Part 2: SQL Partial Credit Prediction")] }),
  new Paragraph({ children: [new TextRun({ text: "Team Einsteinians: Akash Ravandhu, Avi Aggarwal", italics: true })],
    spacing: { after: 160 } }),

  H1("Introduction"),
  P("We predict the partial credit a TA gives an incorrect SQL query q by comparing it with r, a minimally repaired correct version. Our best system, a random forest on AST, clause and text-distance features (Approach 6), scores **RMSE 17.67** on the hidden test set, against 20.79–22.27 for the single-distance methods."),
  P("The training data has 174 (q, r) pairs from 56 questions in four homeworks (3–4 pairs per question) over two SQLite databases (instacart_stu: 83 pairs, spy: 91). Grades average 73.1 (SD 21.5). With so few pairs per question, and possibly new questions at test time, no method uses per-question training data."),

  H1("Methods"),
  H2("Evaluation protocol"),
  B("**Folds.** One fixed 5-fold split (`fold`) for every approach and setting; each question's rows go to different folds, balancing grade level and database. A second split (`gfold`) holds out whole questions, and a third check holds out one homework at a time (LOHO)."),
  B("**No leakage.** IDF weights, TF-IDF vocabularies, distance-to-grade maps and regressors are fitted inside the training folds only."),
  B("**Selection.** Approaches 1–3 are tuned on mean fold RMSE; Approach 6 on the mean of fold and gfold RMSE, since test questions may be unseen. The leaderboard was never used for tuning."),

  H2("Parsing, preprocessing and the parse-failure fallback"),
  P("Queries are cleaned (invisible characters, surrounding whitespace and trailing semicolons removed) and parsed with SQLGlot 26.16 in the SQLite dialect. Tokens come from SQLGlot's tokenizer, lower-cased; identifier quotes are dropped, so quoting style is not a difference. We do no further canonicalization, since r is a minimal edit of q. Five student queries in the training data do not parse. For any pair that does not parse, the AST-based approaches (1A, 1B, 6) fall back to the token edit distance normalized by the longer sequence, mapped linearly to a grade."),
  P("**Distance to grade.** Approaches 1–3 each produce one distance per pair. A map fitted on the training folds turns it into a grade: a monotone isotonic regression, or a least-squares line on the raw, log1p or square-root distance. All predictions are clipped to [0, 100]."),

  H2("Approach 1A: library AST edit distance"),
  P("`sqlglot.diff(q, r)` returns an edit script of Insert, Remove, Update and Move operations (Keep is ignored). Each counts 1. The distance is the count divided by the AST sizes of q and r combined, and an isotonic map gives the grade. The handout's repair `gpa > 3.0` → `gpa >= 3.0` produces 4 edits: Remove `GT`, Insert `GTE`, and a Move for each unchanged child (`gpa`, `3.0`). Weighting Moves by 0 instead was slightly worse (19.12 vs 19.00 fold RMSE)."),
  H2("Approach 1B: IDF-weighted AST edits"),
  P("Each AST node gets a label: its type, plus the name or value for columns, tables, identifiers, literals and functions (e.g. `Column:order_dow`). Over the training-fold queries (q and r of every training pair), idf = log((N+1)/(df+1)) + 1, where df is the number of queries containing the label; unseen labels get the maximum idf. No grades are used, so there is no label leakage. An edit costs the idf of the node it touches (the mean of both nodes for Update and Move). The total cost is divided by the larger idf mass of the two queries and mapped with isotonic regression."),
  H2("Approach 2: text edit distance"),
  P("Levenshtein distance (RapidFuzz) between the SQL token sequences of q and r, divided by their combined length, then a linear map on the square root of the distance."),
  H2("Approach 3: TF-IDF similarity"),
  P("Each query is a TF-IDF vector over its SQL tokens (keywords, identifiers, operators and literals, as single tokens), with sublinear TF and L2 normalization, fitted on the training-fold queries. Distance = 1 − cosine(q, r), with an isotonic map. Token 1–2 and 1–3-grams and literal masking did not help."),
  H2("Approach 6: random forest on AST, clause and distance features"),
  P("A random forest (scikit-learn, 300 trees, min_samples_leaf 2, max_features 0.33, seed 0) predicts the grade from 35 features in four groups:"),
  B("**Distances (4):** the square roots of the 1A, 1B, 2 and 3 distances, each fitted inside the training folds."),
  B("**Missing/extra (4):** the share of r's tokens absent from q, the reverse, and the Insert and Remove counts divided by AST size, so the model can treat missing work and extra work differently."),
  B("**Clause edits (24):** for each of 12 clauses (SELECT list, FROM, JOIN, WHERE, GROUP BY, HAVING, ORDER BY, LIMIT, DISTINCT, WITH, set operation, other), whether an Insert or a Remove falls in it."),
  B("**Size (3):** log AST sizes of q and r and the number of clauses changed."),
  P("We tuned 157 configurations (16 feature sets × 7 ridge penalties; 5 sets × 9 forest settings). Each prediction decomposes into the average training grade plus one contribution per feature, summed along each tree's decision path, which our demo tool prints. Training takes 1.3 s; grading the test set took 2.5 s on Gradescope."),

  H1("Research questions"),
  H2("RQ1: Which approach performs best?"),
  P("Approach 6 is best on every measure (Table 1) and the most stable across folds (SD 0.90 vs 1.7–2.7)."),
  caption("Table 1.", "All approaches. CV = 5-fold on the fold split (mean ± SD over folds); MAE, r and under/over are pooled out-of-fold. gfold holds out whole questions; LOHO holds out one homework. Test = hidden test set (Gradescope); under/over counts are not reported there."),
  table(
    ["Approach", "CV RMSE", "MAE", "r", "Under / over", "gfold RMSE", "LOHO RMSE", "Test RMSE", "Test MAE", "Test r"],
    [
      ["Training mean (baseline)", "21.40 ± 2.07", "16.43", "−0.07", "104 / 70", "21.55", "21.45", "–", "–", "–"],
      ["1A AST edit distance", "19.00 ± 2.69", "14.84", "0.46", "96 / 78", "19.15", "20.50", "21.84", "16.51", "0.31"],
      ["1B IDF-weighted AST edits", "19.26 ± 2.05", "15.01", "0.44", "91 / 83", "19.36", "20.88", "22.27", "16.73", "0.28"],
      ["2 Text edit distance", "19.85 ± 1.85", "15.70", "0.37", "98 / 76", "19.93", "20.83", "21.47", "15.99", "0.36"],
      ["3 TF-IDF similarity", "19.24 ± 1.69", "14.89", "0.44", "99 / 75", "19.41", "21.31", "20.79", "15.15", "0.41"],
      ["**6 Random forest (open)**", "**16.14 ± 0.90**", "**12.26**", "**0.66**", "95 / 79", "**16.52**", "**18.88**", "**17.67**", "**13.42**", "**0.73**"],
    ],
    [2060, 1100, 640, 640, 900, 820, 820, 820, 780, 780],
    { highlight: [5] }),
  spacer(),
  P("**Why the forest works.** A single distance treats every edit alike, but TAs do not: a missing join costs more than an extra column, and a repair matters less in a long query than in a short one. The forest learns these interactions from the missing/extra, clause and size features. In Figure 1, 1A predicts 55–75 for most pairs, while the forest spreads its predictions along the diagonal."),
  new Paragraph({ children: [new ImageRun({ type: "png", data: fs.readFileSync(FIG),
    transformation: { width: 520, height: 240 } })], alignment: AlignmentType.CENTER, keepNext: true }),
  caption("Figure 1.", "Out-of-fold predicted grade against TA grade (fold split, 174 pairs). Both models pull extreme grades toward the middle, but Approach 6 much less."),
  P("**Under-prediction.** Every approach under-predicts more often than it over-predicts (Table 1), because most grades are high: pairs graded 85–100 are under-predicted by 12.2 points on average by Approach 6 (18.4 by the training mean), and pairs graded below 50 are over-predicted by 25.3. Approach 6 under-predicts by more than 20 points on 12 pairs, against 20–24 for Approaches 1–3, so it would generate the fewest regrade requests."),
  P("**Robustness.** Approach 6 works on both databases, though better on spy (RMSE 14.4) than on instacart_stu (17.9, where grades vary more), and on every homework (RMSE 12.7–19.9). It holds up on unseen questions (gfold 16.52) but less so on a held-out homework (18.88), since homeworks differ in grade level (HW4 averages 82, HW1–3 69–72): held-out HW3 is over-predicted by 8 points and HW4 under-predicted by 8. Such a shift fits every method being 1.5–3 RMSE worse on the test set than in CV. The parse fallback is pessimistic: four of the five unparseable pairs were graded 90–96 and predicted 77–79."),
  P("**Can students game it?** A student writes q in the exam and r afterwards, so they control both. Padding both with harmless filler keeps r correct but shrinks every size-normalized distance. We added k tautological conjuncts (`AND 1 = 1`) to the outer WHERE of every training pair and re-graded it with the submitted models (Table 2). Ten conjuncts raise Approach 6's grade by 5.8 points on average, and by up to 49 points on single pairs. The size features that help accuracy enable this exploit; stripping tautologies before grading would close it."),
  caption("Table 2.", "Mean change in predicted grade when q and r are padded identically (submitted models, 169 parseable training pairs)."),
  table(
    ["Padding of q and r", "1A", "1B", "2", "3", "6"],
    [
      ["1 × `AND 1 = 1`", "+0.7", "+0.2", "+0.5", "+0.3", "+1.1"],
      ["3 × `AND 1 = 1`", "+1.8", "+1.5", "+1.1", "+0.7", "+2.5"],
      ["10 × `AND 1 = 1`", "+3.8", "+3.4", "+2.5", "+1.4", "+5.8"],
    ],
    [3360, 1200, 1200, 1200, 1200, 1200]),
  spacer(),

  H2("RQ2: Option A vs Option B"),
  P("The plain edit count (1A) is slightly better than IDF weighting (1B): fold RMSE 19.00 vs 19.26 and test RMSE 21.84 vs 22.27. The difference is small and inconsistent row by row. Their out-of-fold predictions correlate at 0.92, and 1A is closer to the TA grade on 87 pairs and 1B on 82. Table 3 shows that both options depend far more on normalization and on the grade map than on the weighting."),
  P("IDF fails to help because rarity is not importance here. The rarest labels are question-specific columns and literals, so a typo in a literal can cost as much as a missing join, and IDF cannot tell a missing clause from an extra one."),
  caption("Table 3.", "Best fold RMSE of each option for each normalization and grade map (other settings at their best; the linear map uses its best transform)."),
  table(
    ["Option", "None", "|r|", "max(|q|, |r|)", "|q| + |r|", "Linear map", "Isotonic map"],
    [
      ["1A edit count", "19.79", "19.48", "19.42", "**19.00**", "19.56", "**19.00**"],
      ["1B IDF-weighted", "20.13", "19.43", "**19.26**", "**19.26**", "19.32", "**19.26**"],
    ],
    [2160, 1100, 1100, 1300, 1200, 1250, 1250]),
  spacer(),

  H2("RQ3: Design choices for Approach 6"),
  P("We varied the learner, the feature groups and an added LLM grade, keeping all else as submitted (Table 4). Five forest seeds differ by up to 0.10 in mean(fold, gfold) RMSE and by up to 0.43 in LOHO, so smaller differences are noise."),
  caption("Table 4.", "Approach 6 variants (RMSE). LLM rows are from our archived run (same folds, computed before the final submission); the test column is shown where that variant was submitted."),
  table(
    ["Choice", "Variant", "Fold", "gfold", "LOHO", "Test"],
    [
      ["Learner", "**Random forest (submitted)**", "**16.14**", "16.52", "18.88", "**17.67**"],
      ["", "Ridge regression (α = 100)", "17.11", "17.38", "19.79", "–"],
      ["", "Extra trees", "16.65", "16.84", "18.40", "–"],
      ["", "Gradient boosting", "17.94", "18.04", "20.01", "–"],
      ["Features", "without distances", "16.29", "16.88", "18.78", "–"],
      ["", "without missing/extra", "16.22", "16.37", "18.31", "–"],
      ["", "without clause edits", "16.24", "16.54", "18.94", "–"],
      ["", "without size", "16.86", "17.22", "19.87", "–"],
      ["", "with per-question mean grade", "16.40", "16.64", "19.01", "–"],
      ["LLM feature", "forest + mean of gpt-oss:120b and qwen3.8:27b", "15.58", "16.04", "–", "18.20"],
    ],
    [1500, 4260, 900, 900, 900, 900], { textCols: 2, highlight: [0] }),
  spacer(),
  B("**Learner.** The forest beats ridge by about 0.9 (an earlier ridge submission scored 18.73 on the test set) and gradient boosting by 1.7. Ridge cannot express interactions; gradient boosting likely overfits ~140 training rows. Extra trees is worse in CV but better under held-out homeworks (18.40)."),
  B("**Features.** Query size matters most (removing it costs 0.7), then the distances (0.15 on fold, 0.36 on gfold). The other groups, removed or added, change RMSE by less than the seed noise; a per-question mean grade does not help with 2–3 training rows per question."),
  B("**LLM grade.** Zero-shot grades from two Purdue GenAI Studio models (temperature 0; the prompt asks for a 0–100 grade per pair under a clause-based scheme, with no training grades shown) improved CV by 0.5 as a feature, but scored 18.20 on the test set, worse than the forest alone, despite test r = 0.71. Re-grading 40 pairs gave correlation only 0.56 with the first run, so given this instability and the handout's transparency concerns we kept the forest alone."),

  H1("Explainability"),
  B("**1A and 1B** are the easiest to publish in a syllabus (\"the grade falls with the number of AST edits relative to query size\"); 2 and 3 are as simple but ignore SQL structure. But edit counts can mislead: the gpa fix is 4 edits (SQLGlot adds Moves for unchanged children), and adding one HAVING subquery is 25, because SQLGlot removes and re-inserts the whole SELECT."),
    B("**6** explains each grade as the average grade plus per-feature contributions (\"missing tokens −11.9, query size −3.0\"). These are faithful to the model but are not rules: a feature can add points for one pair and subtract them for another, and short queries lose points for being short. For pair 111 (TA grade 0, predicted 59) the explanation shows only small size effects, no hint of why."),
  B("**Label noise limits every method.** Pairs 111 and 112 make similar mistakes on the same question but were graded 0 and 89, and four pairs have q identical to r yet grades of 80–95."),

  H1("Conclusion"),
  P("The best method is the random forest (RMSE 16.14 in CV, 17.67 on test). Option A beats Option B; normalization matters more than weighting."),
  P("**Key limitations.** All methods pull extreme grades toward the middle, under-predicting the best queries by about 12 points; size features can be gamed by padding; and with 174 inconsistently graded pairs, differences below 0.1 RMSE are noise."),
  P("**Future work.** Learn rubric weights per clause (Option C) from the TA explanations, so that \"a missing JOIN costs 20 points\" becomes an explicit, publishable rule, and canonicalize queries before grading, which also closes the padding exploit."),

  H1("References"),
  P("SQLGlot 26.16, SQL parser and diff. https://github.com/tobymao/sqlglot"),
  P("Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12, 2825–2830."),
  P("Breiman, L. (2001). Random Forests. Machine Learning 45, 5–32."),
  P("RapidFuzz 3.13, Levenshtein distance. https://github.com/rapidfuzz/RapidFuzz"),
];

// ---------------------------------------------------------------- document
const doc = new Document({
  creator: "Team Einsteinians",
  title: "CS473 Project Part 2: SQL Partial Credit Prediction",
  styles: {
    default: { document: { run: { font: FONT, size: 22 }, paragraph: { spacing: { line: 264 } } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal",
        run: { font: FONT, size: 34, bold: true }, paragraph: { spacing: { before: 0, after: 60 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true, color: "1F3864" },
        paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 23, bold: true },
        paragraph: { spacing: { before: 140, after: 60 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: {
    config: [
      { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 360, hanging: 260 } } } }] },
      { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 360, hanging: 260 } } } }] },
    ],
  },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  const out = path.join(__dirname, "CS473_Project_Part2_Report.docx");
  fs.writeFileSync(out, buf);
  console.log("wrote", out);
});
