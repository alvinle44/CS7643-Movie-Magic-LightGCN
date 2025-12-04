# Movie Magic: Movie Recommendation with LightGCN

This project implements and evaluates **Light Graph Convolutional Networks (LightGCN)** for movie recommendation using the **MovieLens dataset**. Two variants of the model are studied:

- **Bipartite LightGCN**, which utilizes only user–movie interaction edges to learn embeddings based purely on collaborative filtering signals.
- **Heterogeneous LightGCN**, which augments the bipartite graph with auxiliary **genre** and **tag** nodes connected to movies, enabling the model to incorporate semantic side information through additional message-passing paths.

The primary objective of this project is to assess whether heterogeneous side features meaningfully improve recommendation quality over a strong bipartite baseline and to analyze the effect of dataset scale, training strategy, and model configuration on system performance.

## Dataset

This project uses the **MovieLens 32M dataset**, provided by the GroupLens Research Group. The dataset contains approximately **32 million user ratings across over 2 million users and 87,000 movies**, along with associated metadata including **movie genres and user-generated tags**. Ratings are given on a 0.5–5.0 scale, making the dataset well-suited for implicit-feedback recommendation modeling after threshold-based binarization.

The full dataset is publicly available at:

https://grouplens.org/datasets/movielens/

## Execution Instructions

This project is primarily designed to be run on **Google Colab**.

Standard Colab GPU resources are sufficient for training the **bipartite LightGCN model**. However, due to the increased graph size and memory demands of the heterogeneous model (with genre and tag embeddings), training typically requires an **A100 GPU High-RAM or an equivalent environment** to run reliably.
