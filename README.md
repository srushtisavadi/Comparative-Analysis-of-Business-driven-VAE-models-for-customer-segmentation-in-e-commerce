Customer Segmentation Using Deep Learning
An unsupervised machine learning project that segments customers based on purchasing behavior using Variational Autoencoders (VAE), K-Means clustering and RFM analysis.
Project Overview
This project transforms raw customer order data into customer-level features and identifies meaningful customer groups to support personalized marketing, customer retention and revenue opportunity analysis. The notebook explores multiple segmentation approaches, progressing from a deep autoencoder to a business-focused VAE pipeline.
Objectives
- Identify customer segments based on purchasing behavior.
- Analyze recency, frequency and monetary value (RFM).
- Learn compact customer representations using deep learning.
- Evaluate clustering quality and stability.
- Develop targeted conversion and retention recommendations.
Technology Stack
Technology	Purpose
Python	Programming
PyTorch	Autoencoder and VAE implementation
Pandas, NumPy	Data processing and feature engineering
Scikit-learn	Scaling, clustering and evaluation
SciPy	Statistical analysis
Matplotlib, Seaborn	Data visualization
Jupyter Notebook / Kaggle	Experimentation


Methodology
```mermaid
flowchart TD
 A[Customer Order Dataset] --> B[Data Cleaning and Preprocessing]
 B --> C[Customer Aggregation and RFM Features]
 C --> D[Feature Selection and Robust Scaling]
 D --> E[Variational Autoencoder]
 E --> F[Latent Feature Representation]
 F --> G[K-Means Clustering]
 G --> H[Evaluation and Visualization]
 H --> I[Customer Profiling and Business Recommendations]
```
Key Features
- Missing-value handling and duplicate removal.
- Customer-level aggregation of sales, profit, order frequency and purchasing patterns.
- RFM analysis, category diversity and customer value indicators.
- Variance-based and correlation-based feature selection.
- Deep autoencoder and variational autoencoder experiments.
- K-Means clustering with cluster-count selection using evaluation metrics.
- PCA and t-SNE visualizations for customer segments.
- Cluster stability analysis using Adjusted Rand Index (ARI).
- Business-focused customer profiling and estimated revenue opportunities.
Model Results
The following values are from the saved output of the final optimized experiment in the notebook.
Metric	Recorded Result
Order records	15,549
Unique customers	15,519
Selected features	36
Latent dimensions	12
Selected clusters	7
Silhouette score	0.2702
Davies-Bouldin index	1.0041
Calinski-Harabasz score	214,958.11
Cluster stability (ARI)	0.7195
Best validation loss	0.021660


The silhouette score indicates limited cluster separation, while the recorded ARI indicates moderate stability. These results support exploratory segmentation rather than a claim of production-ready performance.
Business Applications
- Personalized marketing campaigns.
- Conversion of one-time buyers into repeat customers.
- Customer retention and reactivation strategies.
- Customer lifecycle and revenue concentration analysis.
- Identification of potential revenue opportunities.
The dataset is highly imbalanced: approximately 99.8% of customers are one-time buyers. Revenue opportunity calculations are scenario-based estimates, not measured business outcomes.
Dataset
The notebook uses customer_orders.csv from a Kaggle dataset. The original notebook path is:
/kaggle/input/customer-segmentationdataset/customer_orders.csv
The dataset is not included in the supplied notebook. Obtain the original dataset separately and update the CSV paths before running locally.
How to Run
1. Install the required libraries:
pip install pandas numpy torch tensorflow scikit-learn scipy matplotlib seaborn jupyter
2. Place customer_orders.csv in your working directory and update the dataset paths in the notebook.
3. Launch Jupyter Notebook:
jupyter notebook
4. Open customer-segmentation (1)(1).ipynb and execute the cells in order. A CUDA-enabled GPU is optional but can accelerate training. Library version differences may require minor compatibility changes.
Generated Outputs
The final pipeline is designed to export the following artifacts when executed successfully:
- customer_segments_optimized.csv — customer-level segmentation results.
- cluster_summary_optimized.csv — segment-level statistics.
- revenue_opportunity_analysis.csv — estimated revenue opportunities.
- business_segmentation_optimized.pth — model and preprocessing artifacts.
- clustering_metrics_optimized.png — clustering evaluation plots.
- pca_visualization_optimized.png and tsne_visualization_optimized.png — segment visualizations.
Future Scope
- Improve cluster separation and validate segments on new customer data.
- Fit preprocessing exclusively on training data for stronger validation.
- Evaluate customer conversion and retention strategies using actual campaign outcomes.
- Develop an interactive customer analytics dashboard.
Conclusion
This project demonstrates how deep learning and unsupervised clustering can transform transactional data into customer insights and support data-driven business decisions.
