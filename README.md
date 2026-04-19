# Trajectory - Career Recommender System
### Matrix Factorization using RSVD

## Project Overview
**Trajectory** is an intelligent recommendation and prediction system designed to map student career outcomes. Built using **Regularized Singular Value Decomposition (RSVD)**, it uncovers latent patterns in academic performance, skills, and internships to forecast starting salaries, job offers, and professional satisfaction.

The system is built to assist students in understanding their potential career trajectory based on their academic performance (GPA, SAT), skills, and internships.

## Objective
* **Predict** salary, job offers, and satisfaction scores.
* **Analyze** latent factors that contribute to career success.
* **Recommend** suitable paths using matrix decomposition.

## Tech Stack
* **Logic:** Python, NumPy, Pandas
* **Machine Learning:** RSVD (Custom Implementation), Scikit-learn (Preprocessing)
* **Visualization:** Matplotlib, Seaborn
* **Frontend:** Streamlit

## Installation & Setup

1. **Clone the repository** (or navigate to the project folder).
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Train the model**:
   ```bash
   python train.py
   ```
4. **Run the Prediction System**:
   ```bash
   python main.py
   ```

## Folder Structure
* `main.py`: Interactive Terminal interface for predictions.
* `train.py`: Script for model training and asset generation.
* `model.py`: Custom RSVD class implementation.
* `utils.py`: Data cleaning, encoding, and scaling utilities.
* `data/`: Directory for datasets (optional, uses root by default).
* `models/`: Saved model weights and preprocessors.

## Mathematical Foundation
The core idea is to decompose the student-outcome matrix $X$ into two lower-rank matrices $U$ and $V$:
$$X \approx U V^T$$
We minimize the regularized squared error:
$$J = \sum_{i,j} (x_{ij} - u_i \cdot v_j^T)^2 + \lambda(||u_i||^2 + ||v_j||^2)$$

## Predictions
The model predicts:
* **Starting Salary**
* **Number of Job Offers**
* **Career Satisfaction (Scale 1-10)**
* **Work-Life Balance (Scale 1-10)**
* **Years until Promotion**
* **Predicted Job Level (Entry/Mid/Senior)**
* **Entrepreneurship Potential**

## Visualizations Included
* Heatmaps of feature correlations.
* Training convergence loss plots.
* Distribution of salaries across different majors.
* Latent factor impact (via model analysis).
