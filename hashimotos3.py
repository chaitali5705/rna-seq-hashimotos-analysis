# Title : RNA-Seq Based Biomarker Discovery for Hashimoto’s Thyroiditis

# Objective
# The goal of this project is to analyze RNA-seq gene expression data to identify differences between disease (Hashimoto’s thyroiditis) and control samples, 
# to identify potential biomarkers for Hashimoto’s Thyroiditis using RNA-Seq data and basic machine learning techniques.

# Dataset information
## Source: NCBI GEO
### Accession: GSE286332
### Samples:
#### NG - Control
#### TH - Hashimoto's thyroiditis

# Checking if the setup is running without errors
print("complete setup")

# Import necessary libraries
import pandas as pd
import numpy as np

# Load the dataset and check its structure
df = pd.read_csv("dataset/GSE286332_all_sample_rawdata.csv")
print(df.shape)
print(df.columns)
print(df.head())

# Keep only Gene_Symbol and Read_Count columns (for DEG analysis)
# Create a new DataFrame with only the relevant columns for DEG analysis

cols_to_keep = [col for col in df.columns if col == "Gene_Symbol" or col.endswith("_Read_Count")] 
df_clean = df[cols_to_keep]
print(df_clean.shape)
print(df_clean.columns)

# Filter out genes with low expression (e.g., genes with 0 or very low read counts across all samples)
numeric_cols = df_clean.select_dtypes(include=['float64', 'int64']).columns
# Temporarily create a boolean DataFrame to identify genes with expression above 0 in at least one sample
expression_bool = df_clean[numeric_cols] > 0
# Counting how many samples have expression above 0 for each gene
expression_count = expression_bool.sum(axis=1)
# Applying threshold to filter genes expressed in >= 5 samples
df_filtered = df_clean[expression_count >= 5]
# Check the shape of the unfiltered and filtered DataFrames
print("Before filtering:", df_clean.shape)
print("After filtering:", df_filtered.shape)
# The filtering step has reduced the number of genes from 46,427 to 28,854, it is still large, so we proceed to remove duplicate genes.
# First we check for any null values in the Gene_Symbol column
df_filtered['Gene_Symbol'].isnull().sum()
print(df_filtered['Gene_Symbol'].isnull().sum())
# Secondly, we check for duplicate gene symbols
df_filtered['Gene_Symbol'].duplicated().sum()
print(df_filtered['Gene_Symbol'].duplicated().sum())
# there are 0 null values and 0 duplicate gene symbols, so we can proceed with normalization and DEG analysis without worrying about missing or duplicate gene symbols.
# for normalization, we will seperate the gene symbols and read counts(numeric data) into two different DataFrames, then we will apply log transformation to the read counts to stabilize variance and make the data more normally distributed.
df_genes = df_filtered['Gene_Symbol']
df_counts = df_filtered.drop(columns=['Gene_Symbol'])
# Apply log transformation of log2(count + 1) to the read counts
df_counts_log = np.log2(df_counts + 1)
# Combine the gene symbols with the log-transformed read counts
df_normalized = pd.concat([df_genes, df_counts_log], axis=1)
print(df_normalized.shape)
print(df_normalized.columns)
print(df_normalized.head())
# Visualize the distribution of read counts before and after log transformation for a few samples
import matplotlib.pyplot as plt
import seaborn as sns
# Select a few samples to visualize
samples_to_plot = df_counts.columns[:5]  # Select the first 5 samples for visualization
# Plot the distribution of read counts before log transformation
# Before log transformation
plt.figure(figsize=(12, 6))
for sample in samples_to_plot:
    sns.histplot(df_counts[sample], label=sample, kde=False, bins=50, stat="density", alpha=0.5)
plt.xlabel("Read Count")
plt.ylabel("Density")
plt.title("Distribution of Read Counts Before Log Transformation")
plt.legend()
plt.show()
# After log transformation
plt.figure(figsize=(12, 6))
for sample in samples_to_plot: 
    sns.histplot(df_counts_log[sample], label=sample, kde=False, bins=50, stat="density", alpha=0.5)
plt.xlabel("Log2(Read Count + 1)")
plt.ylabel("Density")
plt.title("Distribution of Read Counts After Log Transformation")
plt.legend()
plt.show()
# Visualisation worked, so select all samples.
samples_to_plot = df_counts.columns  # Select all samples for visualization
# Plot the distribution of read counts before log transformation
# Before log transformation
plt.figure(figsize=(12, 6))
for sample in samples_to_plot:
    sns.histplot(df_counts[sample], label=sample, kde=False, bins=50, stat="density", alpha=0.5)
plt.xlabel("Read Count")
plt.ylabel("Density")
plt.title("Distribution of Read Counts Before Log Transformation")
plt.legend()
plt.show()
# After log transformation
plt.figure(figsize=(12, 6))
for sample in samples_to_plot: 
    sns.histplot(df_counts_log[sample], label=sample, kde=False, bins=50, stat="density", alpha=0.5)
plt.xlabel("Log2(Read Count + 1)")
plt.ylabel("Density")
plt.title("Distribution of Read Counts After Log Transformation")
plt.legend()
plt.show()
# The plots look messy due to the large number of samples, but we can see that the log transformation has helped to stabilize the variance and make the distribution more normal, which is beneficial for downstream analysis such as DEG analysis and machine learning modeling.
# but for visualization, we can group the samples by condition (NG vs TH) and plot the distributions separately to get a clearer picture of the differences between the two groups.
# Group the samples by types, NG vs TH Distribution
# Select NG and TH columns
ng_cols = [col for col in df_counts_log.columns if col.startswith("NG")]
th_cols = [col for col in df_counts_log.columns if col.startswith("TH")]
# Flatten values
ng_values = df_counts_log[ng_cols].values.flatten()
th_values = df_counts_log[th_cols].values.flatten()
# Plot distributions
plt.figure(figsize=(12, 6))
sns.histplot(ng_values, bins=50, stat="density", label="NG (No HT)", alpha=0.5)
sns.histplot(th_values, bins=50, stat="density", label="TH (With HT)", alpha=0.5)
plt.xlabel("Log2(Read Count + 1)")
plt.ylabel("Density")
plt.title("Distribution of Expression Values (NG vs TH)")
plt.legend()
plt.show()
# for next steps, we will perform PCA to visualize the overall structure of the data and see if there are any clear separations between the NG and TH groups, then we will perform DEG analysis to identify genes that are differentially expressed between the two groups.
# For PCA, we will have to transpose the data so that samples are rows and genes are columns, then we will standardize the data before applying PCA.
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
# Transpose the data so that samples are rows and genes are columns
df_pca = df_counts_log.transpose()
# Standardize the data
scaler = StandardScaler()
df_pca_scaled = scaler.fit_transform(df_pca)
# Apply PCA
pca = PCA(n_components=2)  # Reduce to 2 principal components for visualization
pca_result = pca.fit_transform(df_pca_scaled)
# Create a DataFrame for PCA results
pca_df = pd.DataFrame(data=pca_result, columns=['PC1', 'PC2'])
# Add sample labels to the PCA DataFrame
pca_df['Sample'] = df_pca.index
pca_df['Group'] = pca_df['Sample'].apply(lambda x: 'NG' if x.startswith('NG') else 'TH')
# Visualize PCA results
plt.figure(figsize=(10, 8))
sns.scatterplot(data=pca_df, x='PC1', y='PC2', hue='Group', style='Group', s=100)
plt.title('PCA of Gene Expression Data')
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.2f}% Variance)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.2f}% Variance)')
plt.legend()
plt.show()
# There is partial clustering, with NG and TH separating along PC1 but showing overlap. This suggests that there are some differences in gene expression between the two groups, but also some shared expression patterns. We will proceed with DEG analysis to identify specific genes that are differentially expressed between NG and TH groups.
# For DEG analysis, we will use the t-test to compare the expression levels of each gene between the NG and TH groups, then we will apply multiple testing correction to control for false discovery rate (FDR).
# Seperate the data into NG and TH groups for DEG analysis
# Create a DataFrame for NG and TH groups
df_ng = df_counts_log[ng_cols]
df_th = df_counts_log[th_cols]
# Perform t-test for each gene
from scipy.stats import ttest_ind
p_values = []
log2_fc = []
# Loop over each gene and perform t-test between NG and TH groups
for i in range(df_counts_log.shape[0]):
    ng_values = df_ng.iloc[i]
    th_values = df_th.iloc[i]
    t_stat, p_val = ttest_ind(
        ng_values, th_values, 
        equal_var=False,
        nan_policy='omit'
        )  # Use Welch's t-test
# Calculate log2 fold change (mean of TH - mean of NG)
    fc = th_values.mean() - ng_values.mean()
    p_values.append(p_val)
    log2_fc.append(fc)
# Create a DataFrame for DEG results
deg_results = pd.DataFrame({
    'Gene': df_filtered["Gene_Symbol"],
    'log2_fold_change': log2_fc,
    'p_value': p_values
})
deg_results = deg_results.dropna(subset=['p_value'])
# Apply multiple testing correction (FDR)
from statsmodels.stats.multitest import multipletests
deg_results['adj_p_value'] = multipletests(deg_results['p_value'], method='fdr_bh')[1]
print(deg_results['p_value'].describe())
print(deg_results['adj_p_value'].describe())

# Filter for significant DEGs (e.g., adj_p_value < 0.1 and log2 fold change > 0.5)
significant_degs = deg_results[
    (deg_results['adj_p_value'] < 0.1) &
    (abs(deg_results['log2_fold_change']) > 0.5)  # Optional: filter for log2 fold change > 1
]

print(f"Number of significant DEGs: {significant_degs.shape[0]}")
print(significant_degs.head())
# The initial filtering with a more lenient threshold (adj_p_value < 0.1 and log2 fold change > 0.5) identified a number of significant DEGs, but to focus on the most robust DEGs, we can apply a more stringent threshold (adj_p_value < 0.05 and log2 fold change > 1) to identify genes that are more likely to be biologically relevant and have stronger differential expression between the NG and TH groups.
# Filter for significant DEGs (e.g., adj_p_value < 0.05 and log2 fold change > 1)
significant_degs = deg_results[
    (deg_results['adj_p_value'] < 0.05) &
    (abs(deg_results['log2_fold_change']) > 1) 
]

print(f"Number of significant DEGs: {significant_degs.shape[0]}")
print(significant_degs.head())
# We have identified a number of significant DEGs between the NG and TH groups. We can further analyze these DEGs to understand their biological functions and pathways, and potentially use them for downstream applications such as machine learning modeling or biomarker discovery.
# Next steps could include:
# plotting a volcano plot to visualize the DEGs, plotting the heatmap of the top DEGs for visualization, performing pathway enrichment analysis to identify biological pathways associated with the DEGs, and using the DEGs as features for machine learning models to classify samples or predict outcomes.
# Volcano plot of DEGs  
# Create a copy of the deg_results DataFrame to avoid modifying the original
volcano_df = deg_results.copy()
# To avoid log(0) issues, we can add a small constant to the adjusted p-values before taking the log10
volcano_df['adj_p_value'] = volcano_df['adj_p_value'].replace(0, 1e-10)  # Replace 0 with a small constant
# Create -log10 of adjusted p-values for the y-axis
volcano_df['-log10_adj_p_value'] = -np.log10(volcano_df['adj_p_value'])
# Define significance thresholds for coloring points
volcano_df['Significant'] = (
    (volcano_df['adj_p_value'] < 0.05) &
    (abs(volcano_df['log2_fold_change']) > 1)
)
# Plot the volcano plot
plt.figure(figsize=(10, 8))
sns.scatterplot(
    data=deg_results, 
    x='log2_fold_change', 
    y=volcano_df['-log10_adj_p_value'], 
    hue=volcano_df['Significant'], 
    palette={True: 'red', False: 'grey'}, 
    alpha=0.5
    )
plt.xlabel('Log2 Fold Change')
plt.ylabel('-Log10 Adjusted P-value')
plt.title('Volcano Plot of DEGs')
# Threshold lines for showing significance
plt.axhline(-np.log10(0.05), color='blue', linestyle='--')  # Significance threshold
plt.axvline(1, color='green', linestyle='--')  # Log2 fold change threshold
plt.axvline(-1, color='green', linestyle='--')  # Log2 fold change threshold
plt.legend(title='Significant DEGs')
plt.show()
# The clustering is huge. 
print((deg_results['log2_fold_change'] > 0).sum())
print((deg_results['log2_fold_change'] < 0).sum())
# The volcano plot shows a large number of DEGs, with many genes showing significant upregulation (positive log2 fold change) and downregulation (negative log2 fold change) between the NG and TH groups. The red points represent the significant DEGs based on the defined thresholds, while the grey points represent non-significant genes. The blue dashed line indicates the significance threshold for adjusted p-values, and the green dashed lines indicate the thresholds for log2 fold change. This visualization helps to identify genes that are both statistically significant and have a meaningful magnitude of change in expression between the two groups.
# But we dont know which gene is which, so we can label the top significant DEGs on the volcano plot to identify specific genes that are driving the differences between the NG and TH groups. We can label the top 10 upregulated and top 10 downregulated DEGs based on their log2 fold change and adjusted p-values.
# Label the top significant DEGs on the volcano plot (smallest adj p-value)
top_genes = volcano_df.nsmallest(10, 'adj_p_value')

# Re-plot the volcano plot with labels
plt.figure(figsize=(10, 8))
sns.scatterplot(
    data=volcano_df, 
    x='log2_fold_change', 
    y=volcano_df['-log10_adj_p_value'], 
    hue=volcano_df['Significant'], 
    palette={True: 'red', False: 'grey'}, 
    alpha=0.5
    )
plt.xlabel('Log2 Fold Change')
plt.ylabel('-Log10 Adjusted P-value')
plt.title('Volcano Plot of DEGs with Top Genes Labeled')
# Threshold lines for significance
plt.axhline(-np.log10(0.05), color='blue', linestyle='--')  # Significance threshold
plt.axvline(1, color='green', linestyle='--')  # Log2 fold change threshold
plt.axvline(-1, color='green', linestyle='--')  # Log2 fold change threshold
# Add labels
for i, (idx, row) in enumerate(top_genes.iterrows()):
    if row['log2_fold_change'] > 0:
        #Right side -> shift right and slightly up
        plt.text(
            row['log2_fold_change'] + 0.8,
            row['-log10_adj_p_value'] + (i * 0.2),
            row['Gene'],
            fontsize=10,
            weight='bold',
            ha='left',
            color='blue'
        )
    else:
        #Left side -> shift left and slightly down
        plt.text(
            row['log2_fold_change'] - 0.8,
            row['-log10_adj_p_value'] - (i * 0.2),
            row['Gene'],
            fontsize=10,
            weight='bold',
            ha='right',
            color='red'
    )
plt.legend(title='Significant DEGs')
plt.show()
# the labels are quiet crowded and unreadable, so we can try labeling with adjustText to avoid overlapping labels and improve readability.

# Re-plot the volcano plot with adjusted labels
plt.figure(figsize=(10, 8))
# scatter data points
sns.scatterplot(
    data=volcano_df, 
    x='log2_fold_change', 
    y='-log10_adj_p_value', 
    hue='Significant', 
    palette={True: 'red', False: 'grey'}, 
    alpha=0.5
    )
# select top genes for labeling
top_genes = volcano_df[
    (abs(volcano_df['log2_fold_change']) > 1)
].nlargest(10, '-log10_adj_p_value')  # Select top 10 genes based on -log10 adjusted p-value
top_up = volcano_df[
    volcano_df['log2_fold_change'] > 2
].nlargest(3, '-log10_adj_p_value')  # Select top 3 upregulated genes
top_down = volcano_df[
    volcano_df['log2_fold_change'] < -2
].nlargest(3, '-log10_adj_p_value')  # Select top 3 downregulated genes
top_genes = pd.concat([top_up, top_down])
print(top_genes[['Gene', 'log2_fold_change', 'adj_p_value']])
print(top_up[['Gene', 'log2_fold_change', 'adj_p_value']])
print(top_down[['Gene', 'log2_fold_change', 'adj_p_value']])
# add labels with lines connecting to points
for i, (idx, row) in enumerate(top_genes.iterrows()):
    y_offset = 0.1 if i % 2 == 0 else -0.1
    if row['log2_fold_change'] > 0:
        x_text = row['log2_fold_change'] + 0.2
        ha='left'
        color='blue'
    else:
        x_text = row['log2_fold_change'] - 0.2
        ha='right'
        color='red'

    y_text = row['-log10_adj_p_value'] + y_offset
    plt.plot(
        [row['log2_fold_change'], x_text],
        [row['-log10_adj_p_value'], y_text],
        color='black',
        linewidth=0.5
    )
        #Right side -> shift right and slightly up
    plt.text(
            x_text,
            y_text,
            row['Gene'],
            fontsize=10,
            weight='bold',
            ha=ha,
            va='center',
            color=color
        )
# Lines and labels
# Threshold lines for significance
plt.axhline(-np.log10(0.05), color='blue', linestyle='--')  # Significance threshold
plt.axvline(1, color='green', linestyle='--')  # Log2 fold change threshold
plt.axvline(-1, color='green', linestyle='--')  # Log2 fold change threshold
plt.xlabel('Log2 Fold Change')
plt.ylabel('-Log10 Adjusted P-value')
plt.title('Volcano Plot of DEGs with Top Genes Labeled')
plt.legend(title='Significant DEGs')
plt.show()

# Moving to plotting a heatmap of the top DEGs to visualize their expression patterns across the samples. We will select the top 20 DEGs based on adjusted p-value and log2 fold change, then create a heatmap to show how these genes are expressed in the NG and TH groups.
df_counts_log.index = df_genes.astype(str).str.strip()  # Ensure gene symbols are strings and remove any leading/trailing whitespace
deg_results['Gene'] = deg_results['Gene'].astype(str).str.strip()  # Ensure gene symbols are strings and remove any leading/trailing whitespace.
# Select top 50 DEGs based on adjusted p-value and log2 fold change
top_genes = deg_results.nsmallest(50, 'adj_p_value')['Gene']
top_genes = top_genes[top_genes.isin(df_counts_log.index)]  # Ensure selected genes are in the expression DataFrame
# Fix data orientation for heatmap (genes as rows, samples as columns)
heatmap_data = df_counts_log.loc[top_genes]
# Check if everything is correct before plotting
print(df_counts_log.index[:5])
print(df_counts_log.shape)
print(len(top_genes))
print(top_genes[:5])
# Add sample group labels for annotation
sample_labels = ['NG' if 'NG' in col else 'TH' for col in heatmap_data.columns]
# Shorten the labels
heatmap_data.columns = [col.replace('_Read_Count', '') for col in heatmap_data.columns]
# Add a color palette for the groups
col_colors = pd.Series(sample_labels, index=heatmap_data.columns).map({'NG': 'blue', 'TH': 'pink'})
# Plot the heatmap
import seaborn as sns
import matplotlib.pyplot as plt

g =sns.clustermap(
    heatmap_data,
    cmap='coolwarm',
    col_colors=col_colors,
    standard_scale=0,  # Standardize genes (rows) to have mean=0 and variance=1
    figsize=(16, 10)
)
plt.setp(g.ax_heatmap.get_xticklabels(), rotation=45, ha='right')  # Rotate x-axis labels for better readability
g.figure.suptitle('Heatmap of Top DEGs')
plt.show()

# The heatmap shows the expression patterns of the top DEGs across the NG and TH samples. The samples are clustered based on their expression profiles, and the color annotations indicate which samples belong to the NG and TH groups. This visualization helps to identify patterns of gene expression that differentiate the two groups, and can provide insights into the biological processes that may be involved in the differences between NG and TH conditions.
# Moving to Pathway Enrichment 
# Install GSEApy for studying pathway enrichment. GSEApy is python library for Gene Set Enrichment Analysis.
# install by typing : pip install gseapy, then import gseapy
import gseapy as gp
import matplotlib.pyplot as plt
# Preparation of gene list
top_genes = significant_degs[
    (significant_degs['adj_p_value'] < 0.05) &
    (abs(significant_degs['log2_fold_change']) > 1)
].nsmallest(200, 'adj_p_value')
gene_list = top_genes['Gene'].tolist()
# Running the Enrichment code
enr = gp.enrichr(
    gene_list=gene_list,
    gene_sets=['KEGG_2021_Human'],
    organism='hsapiens',
    outdir='enrichment_results',
    cutoff=0.05
)
# Check if code ir running right
print(len(gene_list))
# To view results
print(enr.results.head())
print(enr.results.columns)
top = enr.results.sort_values('Adjusted P-value').head(10)

# To visualise results, we will plot a bar plot
import matplotlib.pyplot as plt
import numpy as np

plt.figure(figsize=(8,6))
plt.barh(top['Term'], -np.log10(top['Adjusted P-value']))
plt.xlabel('-log10(adj p-value)')
plt.title('Top Enriched Pathways')
plt.gca().invert_yaxis()
plt.show()

# Gene Oncology (GO) Enrichment Analysis (because the data has samples with cancer as well)
go_enr = gp.enrichr(
    gene_list=gene_list,
    gene_sets=[
        'GO_Biological_Process_2021',
        'GO_Molecular_Function_2021',
        'GO_Cellular_Component_2021'
    ],
    organism='hsapiens',
    outdir='go_results',
    cutoff=0.05
)

# Checking results
print(go_enr.results.head())
print(go_enr.results.columns)

# Select top GO terms
top_go = go_enr.results.sort_values('Adjusted P-value').head(10)

# Plotting bar plot to visualise data
plt.figure(figsize=(8,6))
plt.barh(top_go['Term'], -np.log10(top_go['Adjusted P-value']))
plt.xlabel('-log10(adj p-value)')
plt.title('Top GO Terms')
plt.gca().invert_yaxis()
plt.show()

# Building a Machine Learning Model.
# import important libraries required for ML

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.linear_model import LogisticRegression

# Preparing the feature matrix by transposing the data again (samples as rows)
top_genes = significant_degs.nsmallest(200, 'adj_p_value')['Gene']
#genes = genes[genes.isin(df_counts_log.index)]
X = df_counts_log.loc[top_genes].T

# Preparing Labels for the data (IMPORTANT — same order as columns)
y = pd.Series(sample_labels, index=X.index)
print("X shape:", X.shape)
print("y shape:", y.shape)
print(y.value_counts())

# Train-test split to evaluate model's performance
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Training the Model 
model = RandomForestClassifier(
    n_estimators=200, 
    random_state=42
    )
model.fit(X_train, y_train)

# Prediction by model
y_pred = model.predict(X_test)

#Cross-Validation
from sklearn.model_selection import cross_val_score
cv_model = RandomForestClassifier(n_estimators=200, random_state=42)
scores = cross_val_score(model, X, y, cv=5)

print("Cross-validation scores:", scores)
print("Mean accuracy:", scores.mean())

# Evaluation of model Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# For Creating Confusion Matrix

from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['NG','TH'],
            yticklabels=['NG','TH'])

plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')

plt.show()

# one fold is showing 0.66666667 accuracy, need to figure out why
# check std deviation and Mean Accuracy in data to check model stabibility
print("Std deviation:", np.std(scores))
print("Mean CV accuracy:", scores.mean())
print("Std deviation:", scores.std())
# After confirming model performance, extract feature importance to identify genes that contribute most to classification.
importance_df = pd.DataFrame({
    'Gene': X.columns,
    'Importance': model.feature_importances_
}).sort_values(by='Importance', ascending=False)

print(importance_df.head(10))

# Biomarkers retrieved, next is to visualize top 10 Biomarkers by plotting them

top10 = importance_df.head(10)

plt.figure(figsize=(8,6))
plt.barh(top10['Gene'], top10['Importance'])
plt.gca().invert_yaxis()
plt.title('Top Biomarker Genes (ML)')
plt.xlabel('Importance Score')
plt.show()

# To save results in .csv format
importance_df.to_csv("top_biomarkers.csv", index=False)

# Next is to look for protein-protein Interactions network (from string-db.org; using biomarkers file)
# out of all genes, we will use top 20 - 30 genes 
top_genes = importance_df.head(26)['Gene'].tolist()
print(top_genes)
# First we will filter all meaningful genes
ppi_genes = [g for g in gene_list if not g.startswith('IG') and not g.startswith('LOC')]
print("Filtered PPI genes:")
print(ppi_genes)

# Then we will load the STRING INTERACTIONS file, having mapping and interactions data
interactions = pd.read_csv('string_interactions.tsv', sep='\t')
print("Columns in interactions file:")
print(interactions.columns)

# For further analysis, it is important to identify column names
# (STRING usually gives node1/node2)
col1 = interactions.columns[0]
col2 = interactions.columns[1]

# Combining both columns (nodes)
all_nodes = pd.concat([
    interactions[col1],
    interactions[col2]
])

# After combining columns, calculate the hub score (hub = network/interactions)
degree = all_nodes.value_counts()

# Filtering the top hub genes 
hub_genes = degree.head(10)

hub_df = hub_genes.reset_index()
hub_df.columns = ['Gene', 'Degree']

print("\nTop Hub Genes:")
print(hub_df)

# Visualize data by plotting a barplot
import matplotlib.pyplot as plt

plt.figure(figsize=(8,6))
plt.barh(hub_df['Gene'], hub_df['Degree'])
plt.gca().invert_yaxis()
plt.xlabel('Number of Interactions (Degree)')
plt.title('Top Hub Genes (PPI Interactions)')
plt.show()

# Next step is to identify top hub genes from PPI network
# Hub genes are highly connected nodes in the interaction network. These genes are likely to play central roles in biological processes.

hub_genes = hub_df['Gene'].head(5).tolist()
# Save hub genes for reference
pd.DataFrame(hub_genes, columns=['Hub_Gene']).to_csv('hub_genes.csv', index=False)

print("Top hub genes:", hub_genes)

# Identify strong biomarkers
# Compare machine learning important genes with PPI hub genes.
# Genes present in both are considered strong candidates, as they are both predictive (ML) and biologically central (PPI).
top_ml = importance_df[
    importance_df['Gene'].isin(ppi_genes)
]['Gene'].head(20)
# To find overlapping between ML-important genes and hub genes
common = set(top_ml).intersection(set(hub_df['Gene']))
# Final biomarkers are the genes supported by both ML and interactions analysis
final_biomarkers = list(common)
# Save final biomarker list
pd.DataFrame(final_biomarkers, columns=['Biomarker']).to_csv('final_biomarkers.csv', index=False)

print("Final biomarkers (ML + PPI):", final_biomarkers)

#Over

