Topic: RNA-Seq Analysis of Hashimoto’s Thyroiditis

*Project Overview -

This project focuses on analyzing RNA-seq gene expression data to study Hashimoto’s thyroiditis.
The aim was to classify disease vs control samples and identify key genes associated with the condition using a combination of machine learning and biological network analysis.

*Workflow
1. Data Processing
Loaded and structured RNA-seq dataset
Handled missing values
Prepared data for analysis
2. Machine Learning Model
Built a Random Forest classifier
Performed train-test split and cross-validation
Evaluated model performance and stability
3. Feature Importance
Extracted important genes using model feature importance
Reduced high-dimensional gene data to key contributors
4. PPI Network Analysis
Used STRING database to construct protein-protein interaction network
Analyzed gene interactions to understand biological relationships
5. Hub Gene Identification
Identified highly connected genes (hub genes) based on interaction degree
These genes indicate central roles in disease-related processes
6. Biomarker Identification
Compared machine learning results with PPI network
Identified CXCR4 as a gene supported by both approaches

*Key Results-

1. Top Hub Genes: CD8A, ITGAL, CD27, CXCR5, GZMK
2. Final Candidate Biomarker: CXCR4

*Key Takeaways

1. Machine learning helps identify predictive gene patterns
2. Network analysis provides biological context
3. Combining both approaches improves confidence in results

x_x Limitations:

1. Small dataset size
2. Possible overfitting
3. No external validation

*Tools Used - 
Python (pandas, numpy, matplotlib, seaborn) ; 
scikit-learn (Random Forest) ; 
STRING database.

Project Files:
hashimotos3.py , 
hub_genes.csv , 
final_biomarkers.csv , 
string_interactions.tsv , 
images of plots, heatmap, PCA.

**Note

This project was developed as part of learning bioinformatics and demonstrates a complete workflow from data processing to biological interpretation.
