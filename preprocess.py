import os
import requests
from tqdm import tqdm
import zipfile
import pandas as pd
import torch

# Configuration
DATA_DIR = "./data"
ZIP_PATH = os.path.join(DATA_DIR, "ml-32m.zip")
EXTRACT_DIR = os.path.join(DATA_DIR, "ml-32m")
OUTPUT_PATH = os.path.join(DATA_DIR, "processed_movielens.pt")
RATING_THRESHOLD = 4.0
GRAPH_TYPE = 'bipartite' # bipartite or heterogeneous

def download_data(url="https://files.grouplens.org/datasets/movielens/ml-32m.zip",
                  zip_path=ZIP_PATH,
                  extract_dir=EXTRACT_DIR):
    """
    Downloads MovieLens 32M dataset if not already downloaded and unzip it.
    """
    if os.path.exists(extract_dir):
        print("Ready to Process Data")
        return
        
    if not os.path.exists(zip_path):
        print("Downloading MovieLens 32M...")
        
        os.makedirs(DATA_DIR, exist_ok=True)
        
        response = requests.get(url, stream=True)
        total = int(response.headers.get("content-length", 0))
        
        with open(zip_path, "wb") as file, tqdm(
            total=total, unit="B", unit_scale=True, desc="Downloading ml-32m"
        ) as bar:
            for chunk in response.iter_content(8192):
                size = file.write(chunk)
                bar.update(size)
                
        print("Download Complete")

    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(os.path.dirname(EXTRACT_DIR))
    
    print(f"Unzipping Complete at {extract_dir}")

def preprocess_data(extract_dir=EXTRACT_DIR,
                    output_path=OUTPUT_PATH,
                    rating_threshold=RATING_THRESHOLD,
                    graph=GRAPH_TYPE):
    """
    Preprocess MovieLens into a bipartite or heterogeneous graph

    Args:
        extract_dir (str): Path to unzipped MovieLens dataset.
        output_path (str): Path to save processed torch file.
        rating_threshold (float): Only include ratings >= threshold.
        graph (str): bipartite or heterogeneous
    Returns:
        dict: A dictionary containing:
            - edge_index (tensor): Tensor of shape [2, num_edges]
            - num_users (int): Number of unique users
            - num_items (int): Number of unique movies
            - num_nodes (int): Total number of nodes
            - user_id_map (dict):  Mapping from original user IDs to contiguous indices [0, num_users-1]
            - item_id_map_local (dict): mapping from original movie IDs to contiguous indices [0, num_items-1] for reference
            - item_id_map_offset (dict): Mapping from original movie IDs to contiguous indices offset by num_users for GNN indexing
    """
    print("Preprocessing Data Started")
    ratings_file = os.path.join(extract_dir, "ratings.csv")
    movies_file = os.path.join(extract_dir, "movies.csv")
    tags_file = os.path.join(extract_dir, "tags.csv")
    links_file = os.path.join(extract_dir, "links.csv")

    ratings = pd.read_csv(ratings_file)
    movies = pd.read_csv(movies_file)
    tags = pd.read_csv(tags_file)
    links = pd.read_csv(links_file)
    
    ratings = ratings[ratings["rating"] >= rating_threshold].copy() # An edge exists if a user rates a movie higher than or equal to threshold
    ratings = ratings.groupby('userId').filter(lambda x: len(x) > 0) # Removes isolated nodes
    ratings = ratings.groupby('movieId').filter(lambda x: len(x) > 0) # Removes isolated nodes

    # Map original IDs to contiguous local IDs (0 to N-1 indices)
    unique_users = sorted(ratings["userId"].unique())
    unique_movies = sorted(ratings["movieId"].unique())
    
    u2id = {u: i for i, u in enumerate(unique_users)}
    m2id_local = {m: i for i, m in enumerate(unique_movies)}
    
    num_users = len(u2id)
    num_items = len(m2id_local)
    
    m2id_offset = {m: i + num_users for m, i in m2id_local.items()} # Prevents indices overlap with userId
    
    ratings["userId"] = ratings["userId"].map(u2id)
    ratings["movieId"] = ratings["movieId"].map(m2id_offset)

    edge_index = torch.stack([
        torch.tensor(ratings["userId"].values, dtype=torch.long),
        torch.tensor(ratings["movieId"].values, dtype=torch.long)
    ], dim=0)

    data = {
        "edge_index": edge_index,
        "num_users": num_users,
        "num_items": num_items,
        "num_nodes": num_users + num_items,
        "user_id_map": u2id,
        "item_id_map_local": m2id_local,
        "item_id_map_offset": m2id_offset
    }
    
    torch.save(data, output_path)
    print("Preprocessing Data Completed")


download_data()
preprocess_data()



    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    