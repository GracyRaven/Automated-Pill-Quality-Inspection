# Automated-Pill-Quality-Inspection

This project is a computer vision system that inspects pill images for defects using traditional image processing and machine learning, without deep learning. Manual inspection can be slow and inconsistent, so the system is designed as a first-line screening tool. It classifies each pill as good or defective and also identifies the defect category: crack, scratch, contamination, faulty imprint, color, combined defects or wrong pill type.

Each image is first resized, converted to grayscale, enhanced with CLAHE and median filtered to reduce noise. A custom-trained Haar cascade then detects the pill, and contour analysis tightens the bounding box around it.

From the detected region, the system extracts 18 handcrafted features describing shape, color and texture, including GLCM and Local Binary Pattern measures. Support Vector Machine, Random Forest and K-Nearest Neighbors classifiers are trained and compared using stratified cross-validation. A reference-based localization step also looks for unusual regions on the pill surface.

The project is written in Python using OpenCV, NumPy, pandas, scikit-learn, Matplotlib and joblib. The code is split into separate modules for preprocessing, detection, feature extraction, dataset building, model training and defect localization, with a Jupyter notebook that brings the workflow together.

A Streamlit dashboard lets you upload a pill image in your browser and see the detected pill, the predicted class, the confidence score and a pass or fail verdict. To start it, run `streamlit run app.py`.
