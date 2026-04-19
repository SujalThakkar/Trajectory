# Trajectory: Matrix Factorization via Regularized SVD (RSVD)
## Topic: Student Career Path Prediction and Recommender System

---

## 1. Abstract
This project implements a **Regularized Singular Value Decomposition (RSVD)** framework to predict career outcomes for students. By treating student data and career metrics as a unified matrix, we employ Matrix Factorization to uncover **Latent Factors**—unobserved variables that represent a student's underlying professional potential. The system provides quantitative predictions for salary, job offers, and satisfaction, supplemented by AI-driven qualitative insights.

---

## 2. Theoretical Foundation & Mathematical Background

### 2.1 The Linear Algebra Perspective
At its core, this project is an application of **Matrix Decomposition**. Any matrix $A \in \mathbb{R}^{m \times n}$ can be decomposed into three matrices:
$$A = U \Sigma V^T$$
Where:
- **$U$**: An orthogonal matrix represent the relationship between students and latent concepts.
- **$\Sigma$**: A diagonal matrix of **singular values** representing the strength of each latent concept.
- **$V$**: An orthogonal matrix representing the relationship between features (GPA, Salary, etc.) and latent concepts.

### 2.2 RSVD and Stochastic Gradient Descent (SGD)
In a recommender system context, we often deal with incomplete data and non-square matrices. RSVD approximates the original matrix $X$ by the dot product of two lower-rank matrices $U$ and $V$:
$$X \approx U V^T$$

The model is optimized by minimizing the **Regularized Mean Squared Error (MSE)**:
$$L = \min_{U, V} \sum_{(i,j) \in K} (x_{ij} - u_i \cdot v_j^T)^2 + \frac{\lambda}{2} (||u_i||^2 + ||v_j||^2)$$

- **Stochastic Gradient Descent (SGD)**: We update the latent vectors iteratively:
  - Error: $e_{ij} = x_{ij} - \hat{x}_{ij}$
  - Update $u_i$: $u_i \leftarrow u_i + \gamma \cdot (e_{ij} \cdot v_j - \lambda \cdot u_i)$
  - Update $v_j$: $v_j \leftarrow v_j + \gamma \cdot (e_{ij} \cdot u_i - \lambda \cdot v_j)$

---

## 3. Data Description & Preprocessing

### 3.1 The Dataset
The system utilizes a dataset of **400+ students** with the following features:
- **Input Features**: Age, Gender, High School GPA, SAT Score, University GPA, Field of Study, Internships, Projects, Certifications, Soft Skills, Networking.
- **Target Outcomes**: Starting Salary, Job Offers, Career Satisfaction, Years to Promotion, Current Job Level, Work-Life Balance, Entrepreneurship.

### 3.2 Preprocessing Pipeline
1.  **Label Encoding**: Categorical text (e.g., "Computer Science") is mapped to integers.
2.  **Min-Max Scaling**: All numerical values are scaled to the $[0, 1]$ range. This is critical for RSVD because a raw "SAT Score" of 1500 would otherwise dominate a "GPA" of 3.8 during gradient updates, leading to unstable learning.
3.  **Matrix Transformation**: The data is converted into a structured NumPy array for efficient matrix operations.

---

## 4. Implementation Architecture

### 4.1 `model.py` (Algorithm Implementation)
The class `RSVD` is implemented from scratch using **NumPy**.
- **Initialization**: Latent matrices $U$ and $V$ are initialized with small random values.
- **The Fit Loop**: Iterates through epochs, shuffling data to ensure the SGD doesn't get stuck in local minima.
- **Regularization**: The `reg` parameter ($\lambda$) ensures weights don't explode, which improves generalization on new student profiles.

### 4.2 `main.py` (Inference & Prediction)
The system handles "New Users" using a technique called **Latent Factor Inference**:
1.  The user enters their profile.
2.  The system treats the user's input as a new row vector.
3.  Using the pre-trained Feature Matrix $V$, the system solves for the user's specific latent vector $u_{new}$ via the normal equation (closed-form ridge solution).
4.  $u_{new}$ is then multiplied back by $V$ to reconstruct the entire row, including the "missing" predicted outcomes.

---

## 5. Performance and Results
- **Loss Convergence**: The model typically converges within 100 epochs, as shown in `convergence_plot.png`.
- **R² Score**: The model achieves high accuracy in predicting continuous variables like Salary, as it learns the correlation between academic excellence and market value.

---

## 6. Viva Questions & Expert Answers

**Q1: What is the difference between SVD and RSVD?**
*Answer*: Standard SVD requires a complete matrix and is computationally expensive. RSVD (Regularized SVD) uses SGD to approximate the decomposition, handles missing values naturally, and uses regularization to prevent overfitting.

**Q2: Why is Regularization important in Matrix Factorization?**
*Answer*: Without regularization, the latent factors $u_i$ and $v_j$ can become very large to perfectly fit the training data. This leads to **overfitting**, where the model fails to predict accurately for new students. $\lambda$ keeps the values "simple."

**Q3: How does Linear Algebra play a role in this Career System?**
*Answer*: This is a classic **Dimensionality Reduction** problem. We transform 18+ high-dimensional features into 10 **Latent Dimensions**. These dimensions represent abstract "concepts" (e.g., 'Technical Depth', 'Leadership Potential') which are the true drivers of career success.

**Q4: What is "Cold Start" and how did you solve it?**
*Answer*: Cold start occurs when a new student (not in training) wants a prediction. We solved it by projecting the new student's known attributes onto the pre-computed Latent Space of features ($V$), effectively finding which "Latent Archetype" they belong to.

**Q5: Why use MinMaxScaler instead of StandardScaler?**
*Answer*: RSVD's optimization relies on the dot product of $U$ and $V$. Having a bounded range $[0, 1]$ makes the initialization of latent factors and the selection of the learning rate ($\gamma$) much more predictable and stable.

---

## 7. Conclusion
This project successfully demonstrates that career outcomes are not random but follow latent patterns that can be modeled using Linear Algebra. By implementing RSVD from scratch, we've created a system that is not only mathematically rigorous but also provides practical value to students planning their professional trajectories.
