# StockScribe AI — Project explanation and interview guide

## 1. Problem statement

Warehouses often count stock on paper. An employee must later enter each item code and stock quantity into digital systems. Manual data entry is repetitive and can introduce transcription mistakes. StockScribe converts a standard sheet into structured records while keeping a human responsible for final verification.

**Hinglish:** Warehouse ya college store mein stock counting paper par ho sakti hai. Har SKU aur quantity dobara manually type karna time-consuming hota hai. Hamara model handwriting se digits recognize karta hai, uncertain predictions ko flag karta hai aur operator verify karke inventory data save karta hai.

## 2. What's significant about this project?

This is not just a digit classification notebook. It combines a trained computer-vision pipeline, reproducible experiment, confidence-aware predictions, user experience, human review, REST API, database, audit trail, downloadable CSV, offline inference and CI tests. The project demonstrates the end-to-end ML engineering lifecycle.

## 3. Mathematical intuition

An input cell is represented as a 64-dimensional vector of pixel densities. The radial-basis kernel computes similarity:

K(x, z) = exp(-gamma * ||x - z||²)

The support vector machine chooses a class through pairwise decision rules, with support vectors defining the decision surfaces. A logistic classifier translates SVM scores into a normalized probability vector. The greatest score picks the prediction; the top three are shown during review. A score is a model estimate, not certainty.

## 4. Why use four data splits?

- Training: fit candidate models.
- Validation: select the best candidate.
- Calibration: fit the score-to-probability mapping and determine the confidence threshold.
- Test: measure unseen examples with no fitting on the test set.

Augmentation generates transformations of the training images. Splitting first is important: otherwise modified copies of the same digit can leak into test data and inflate results.

## 5. Why do we need human review if accuracy is 97%?

Even a tiny per-digit error rate compounds across multiple cells. Assuming independent errors, 97% per digit would imply approximately 0.97^7 = 80.8% all-seven-digit accuracy; actual errors may not be independent. We measured 81.67% full-row exact accuracy in our simulated warehouse sheets, while clean test digit accuracy was 97.04%. The prototype does not auto-post a sheet even if all predictions have high confidence.

**Hinglish:** 97% digit accuracy ka matlab 97% full inventory row accuracy nahi hai. Ek row mein 7 digits hain; ek bhi wrong digit poori SKU ya quantity ko wrong bana sakta hai. Isliye uncertainty threshold aur compulsory human validation use kiya gaya hai.

## 6. Demonstration plan (90 seconds)

1. Open the browser-only demo or Python dashboard.
2. Click Try sample sheet, show the source image and per-digit suggestions.
3. Edit one predicted value; demonstrate the audit.
4. Acknowledge, save and show inventory history and CSV export.
5. Open Model evaluation and discuss 97.04% digit accuracy versus 81.67% row exact match.
6. Explain where real operational testing is needed and what you would improve next.

## 7. Interview questions

**Why SVM instead of deep learning?** With a small 8×8 benchmark, an RBF SVM is a strong classical baseline and can run on CPU. Compare it to a linear model and dummy baseline. A more complex CNN would require better high-resolution and real-domain data to assess fairly.

**What is the business value?** The system is designed to reduce transcription effort and preserve a correction trace. We haven't measured actual time savings or business ROI yet.

**How do you handle uncertain predictions?** Blanks abstain; a threshold and row rules flag cases for attention. All records are required to be reviewed explicitly. The original machine reading is retained to analyze errors.

**How do you prevent data leakage?** Original examples are separated before augmentation. Model fitting, model selection, calibration and testing have separate sample sets. Simulated sheets are composed from test images, not training images.

**Can this read arbitrary receipts or bills?** No. It handles the defined aligned fixed-layout seven-digit-per-row stock count form. An unrestricted OCR solution would need text detection, layout recognition and a much broader labeled dataset.

**What's next?** Collect real warehouse forms with consent, measure writer/site-disjoint accuracy and human review effort, evaluate segmentation and higher-resolution models, validate against a catalog and connect to an actual warehouse-management system.

## 8. Suggested portfolio bullet after you have reviewed and run it

Built an end-to-end human-in-the-loop inventory digitization prototype using Python, scikit-learn, FastAPI, and SQLite; compared three models, obtained 97.04% held-out handwritten digit accuracy and 81.67% exact row accuracy on simulated forms, and implemented confidence-based review, auditable corrections, CSV export, and browser-only SVM inference.

Do not describe the data as real warehouse scans or claim production deployment, ROI, or a guaranteed hiring outcome.
