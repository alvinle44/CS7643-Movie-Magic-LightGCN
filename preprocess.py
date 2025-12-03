import os
import requests
from tqdm import tqdm
import zipfile
import pandas as pd
import torch
import numpy as np
import re

# Configuration
DATA_DIR = "./data"
ZIP_PATH = os.path.join(DATA_DIR, "ml-32m.zip")
EXTRACT_DIR = os.path.join(DATA_DIR, "ml-32m")
BIPARTITE_OUTPUT_PATH = os.path.join(DATA_DIR, "bipartite_movielens.pt")
HETERO_OUTPUT_PATH    = os.path.join(DATA_DIR, "hetero_movielens.pt")
rating_threshold = 4.0
tags_freq = 200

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

def bipartite_process(extract_dir=EXTRACT_DIR, output_path=BIPARTITE_OUTPUT_PATH, rating_threshold=rating_threshold):
    """
    Preprocess MovieLens for a bipartite graph

    Args:
        extract_dir (str): Path to unzipped MovieLens dataset.
        output_path (str): Path to save processed torch file.
        rating_threshold (float): Only include ratings >= threshold.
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

    ratings = pd.read_csv(ratings_file)
    
    ratings = ratings[ratings["rating"] >= rating_threshold].copy() # An edge exists if a user rates a movie higher than or equal to threshold
    ratings = ratings.groupby('userId').filter(lambda x: len(x) > 0) # Removes isolated nodes
    ratings = ratings.groupby('movieId').filter(lambda x: len(x) > 0) # Removes isolated nodes

    # Map original IDs to contiguous local IDs (0 to N-1 indices)
    unique_users = sorted(ratings["userId"].unique())
    unique_movies = sorted(ratings["movieId"].unique())
    
    u2id = {u: i for i, u in enumerate(unique_users)}
    m2id = {m: i for i, m in enumerate(unique_movies)}
    
    num_users = len(u2id)
    num_items = len(m2id)
    
    offset_id = {m: i + num_users for m, i in m2id.items()} # Prevents indices overlap with userId
    
    ratings["userId"] = ratings["userId"].map(u2id)
    ratings["movieId"] = ratings["movieId"].map(offset_id)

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
        "item_id_map_local": m2id,
        "item_id_map_offset": offset_id
    }
    
    torch.save(data, output_path)
    print("Preprocessing Data Completed")

def hetero_process(extract_dir=EXTRACT_DIR, output_path=HETERO_OUTPUT_PATH, rating_threshold=rating_threshold, tags_freq=tags_freq):
    """
    Preprocess MovieLens for a heterogeneous graph

    Args:
        extract_dir (str): Path to unzipped MovieLens dataset.
        output_path (str): Path to save processed torch file.
        rating_threshold (float): Only include ratings >= threshold.
    Returns:
        dict: A dictionary containing:

    """
    print("Preprocessing Bipartite Data Started")
    
    # ---------------------------------------
    # 1. User -> Movie edges (ratings file)
    # ---------------------------------------
    ratings_file = os.path.join(extract_dir, "ratings.csv")
    ratings = pd.read_csv(ratings_file)
    
    ratings = ratings[ratings["rating"] >= rating_threshold].copy()
    ratings = ratings.groupby('userId').filter(lambda x: len(x) > 0)
    ratings = ratings.groupby('movieId').filter(lambda x: len(x) > 0)

    unique_users = sorted(ratings["userId"].unique())
    unique_movies = sorted(ratings["movieId"].unique())
    
    u2id = {u: i for i, u in enumerate(unique_users)}
    m2id = {m: i for i, m in enumerate(unique_movies)}
    
    num_users = len(u2id)
    num_movies = len(m2id)
    
    movie_offset = m2id 

    ratings["userId"] = ratings["userId"].map(u2id)
    ratings["movieId"] = ratings["movieId"].map(movie_offset)

    edge_user_movie = torch.stack([
        torch.tensor(ratings["userId"].values, dtype=torch.long),
        torch.tensor(ratings["movieId"].values, dtype=torch.long)
    ], dim=0)

    edge_movie_user = torch.stack([
        edge_user_movie[1], 
        edge_user_movie[0]
    ], dim=0)

    # ---------------------------------------
    # 2. Movie -> Genre (movies file)
    # ---------------------------------------
    movies_file = os.path.join(extract_dir, "movies.csv")
    movies = pd.read_csv(movies_file)
    
    movies = movies[movies["movieId"].isin(unique_movies)]
    movies["genres"] = movies["genres"].apply(lambda x: x.split("|"))
    
    unique_genres = sorted({g for lst in movies["genres"].tolist() for g in lst})
    g2id = {g: i for i, g in enumerate(unique_genres)}
    
    num_genres = len(g2id)
    
    genre_offset = g2id
    
    mid_gid_mapping = []
    for idx, row in movies.iterrows():
        m = movie_offset[row["movieId"]]
        for g in row["genres"]:
            mid_gid_mapping.append((m, genre_offset[g]))
    
    movie_genre_df = pd.DataFrame(mid_gid_mapping, columns=["movieId", "genreId"])
    
    edge_movie_genre = torch.from_numpy(
        np.vstack([
            movie_genre_df["movieId"].values,
            movie_genre_df["genreId"].values
        ])
    ).long()

    edge_genre_movie = torch.stack([
        edge_movie_genre[1],
        edge_movie_genre[0]
    ], dim=0)

    # ---------------------------------------
    # 3. Movie -> Tags (tags file)
    # ---------------------------------------
    tags_file = os.path.join(extract_dir, "tags.csv")
    tags = pd.read_csv(tags_file)

    tags = tags[tags["movieId"].isin(unique_movies)]
    frequent_tags = tags["tag"].value_counts()
    frequent_tags = frequent_tags[frequent_tags >= tags_freq]
    tags = tags[tags["tag"].isin(frequent_tags.index)]
    
    unique_tags = sorted(frequent_tags.index)
    t2id = {t: i for i, t in enumerate(unique_tags)}
    
    num_tags = len(t2id)
    
    tags_offset = t2id
    
    tags["movieId"] = tags["movieId"].map(movie_offset)
    tags["tagId"] = tags["tag"].map(tags_offset)
    
    edge_movie_tag = torch.stack([
        torch.tensor(tags["movieId"].values, dtype=torch.long),
        torch.tensor(tags["tagId"].values, dtype=torch.long)
    ], dim=0)

    edge_tag_movie = torch.stack([
        edge_movie_tag[1],
        edge_movie_tag[0]
    ], dim=0)

    # ---------------------------------------
    # 4 Movie -> Time Buckets (year extraction)
    # ---------------------------------------

    def extract_year(title):
        year = re.search(r'\((\d{4})\)', title)
        if year:
            return int(m.group(1))
        return None

    def year_to_bucket(year):
        if year is None:
            return None
        if year < 1980: return "pre-1980"
        elif year < 1990: return "1980s"
        elif year < 2000: return "1990s"
        elif year < 2010: return "2000s"
        elif year < 2020: return "2010s"
        return "2020s"
    
    # Extract years
    movies["year"] = movies["title"].apply(extract_year)
    movies["time_bucket"] = movies["year"].apply(year_to_bucket)

    # Year Buckets
    time_buckets = ["pre-1980", "1980s", "1990s", "2000s", "2010s", "2020s"]
    tb2id = {tb: i for i, tb in enumerate(time_buckets)}

    num_time = len(time_buckets)

    
    movie_time_edges = [[], []]  # movieId → time bucket ID

    for idx, row in movies.iterrows():
        m = movie_offset[row["movieId"]]
        tb = row["time_bucket"]
        if tb is None:
            continue
        tbid = tb2id[tb]
        movie_time_edges[0].append(m)
        movie_time_edges[1].append(tbid)

    edge_movie_time = torch.tensor(movie_time_edges, dtype=torch.long)

    # Reverse edge (time → movie)
    edge_time_movie = torch.stack([
        edge_movie_time[1],
        edge_movie_time[0]
    ], dim=0)

    # ---------------------------------------
    # 5. Save everything
    # ---------------------------------------
    data = {
        "node_maps": {
            "users": u2id,
            "movies": m2id,
            "genres": g2id,
            "tags": t2id
        },

        "num_nodes": {
            "user": num_users,
            "movie": num_movies,
            "genre": num_genres,
            "tag": num_tags,
            "time": num_time
        },

        "edge_index_dict": {
            ("user", "movie"): edge_user_movie,
            ("movie", "user"): edge_movie_user,
            
            ("movie", "genre"): edge_movie_genre,
            ("genre", "movie"): edge_genre_movie,
            
            ("movie", "tag"): edge_movie_tag,
            ("tag", "movie"): edge_tag_movie,

            ("movie", "time"): edge_movie_time,
            ("time", "movie"): edge_time_movie,
            
        }
    }

    torch.save(data, output_path)
    print("Preprocessing Heterogeneous Data Completed")

if __name__ == "__main__":
    download_data()
    bipartite_process()
    hetero_process()