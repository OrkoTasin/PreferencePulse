# ===================================================================
# PreferencePulse: A Dynamic User Preference Learning Recommender System
# ===================================================================
# Standalone Python Script Version (Using scikit-learn only)
# ===================================================================

import sys
import subprocess
import os

# ===================================================================
# SECTION 1: Install Dependencies
# ===================================================================

print("Installing dependencies...")
try:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn", "-q"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "pandas", "-q"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "numpy", "-q"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "matplotlib", "-q"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "scipy", "-q"])
    print("Dependencies installed successfully!")
except Exception as e:
    print(f"Warning: {e}")
    print("Continuing with existing packages...")

# ===================================================================
# SECTION 2: Download MovieLens 100k Dataset
# ===================================================================

import zipfile
import urllib.request

# Download and extract MovieLens 100k dataset
dataset_url = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
dataset_path = "ml-100k.zip"

if not os.path.exists("ml-100k"):
    print("Downloading MovieLens 100k dataset...")
    urllib.request.urlretrieve(dataset_url, dataset_path)
    print("Extracting dataset...")
    with zipfile.ZipFile(dataset_path, 'r') as zip_ref:
        zip_ref.extractall()
    print("Dataset ready!")
else:
    print("Dataset already exists.")

# ===================================================================
# SECTION 3: Import Libraries
# ===================================================================

import numpy as np
import pandas as pd
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Scikit-learn for collaborative and content-based filtering
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split as sk_train_test_split

# Scipy for sparse matrices
from scipy.sparse import csr_matrix

# Visualization
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

print("All libraries imported successfully!")

# ===================================================================
# SECTION 4: Load and Preprocess Data
# ===================================================================

def load_data():
    """Load MovieLens 100k dataset files"""
    
    # Load ratings data (user_id, item_id, rating, timestamp)
    ratings = pd.read_csv('ml-100k/u.data', 
                          sep='\t', 
                          names=['user_id', 'item_id', 'rating', 'timestamp'],
                          encoding='latin-1')
    
    # Load movie data (item_id, title, genres)
    movies = pd.read_csv('ml-100k/u.item', 
                         sep='|', 
                         names=['item_id', 'title', 'release_date', 'video_release_date',
                               'imdb_url', 'unknown', 'Action', 'Adventure', 'Animation',
                               'Children', 'Comedy', 'Crime', 'Documentary', 'Drama',
                               'Fantasy', 'Film-Noir', 'Horror', 'Musical', 'Mystery',
                               'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western'],
                         encoding='latin-1')
    
    # Load user data
    users = pd.read_csv('ml-100k/u.user', 
                       sep='|', 
                       names=['user_id', 'age', 'gender', 'occupation', 'zip_code'],
                       encoding='latin-1')
    
    return ratings, movies, users

def preprocess_data(ratings, movies, users):
    """Preprocess and merge datasets"""
    
    # Check for missing values
    print("Missing values in ratings:", ratings.isnull().sum().sum())
    print("Missing values in movies:", movies.isnull().sum().sum())
    print("Missing values in users:", users.isnull().sum().sum())
    
    # Merge ratings with movie information
    data = ratings.merge(movies[['item_id', 'title']], on='item_id', how='left')
    
    # Create genre string for content-based filtering
    genre_cols = ['unknown', 'Action', 'Adventure', 'Animation', 'Children', 
                  'Comedy', 'Crime', 'Documentary', 'Drama', 'Fantasy', 
                  'Film-Noir', 'Horror', 'Musical', 'Mystery', 'Romance', 
                  'Sci-Fi', 'Thriller', 'War', 'Western']
    
    movies['genres'] = movies[genre_cols].apply(
        lambda row: ' '.join([col for col in genre_cols if row[col] == 1]), 
        axis=1
    )
    
    print(f"\nDataset loaded successfully!")
    print(f"Total ratings: {len(ratings)}")
    print(f"Total movies: {len(movies)}")
    print(f"Total users: {len(users)}")
    print(f"Rating range: {ratings['rating'].min()} - {ratings['rating'].max()}")
    
    return data, movies, users

# Load and preprocess data
ratings, movies, users = load_data()
data, movies, users = preprocess_data(ratings, movies, users)

# Display sample data
print("\nSample Ratings:")
print(data.head(10))
print("\nSample Movies with Genres:")
print(movies[['item_id', 'title', 'genres']].head(10))

# ===================================================================
# SECTION 5: Build Collaborative Filtering Model (Matrix Factorization with NMF)
# ===================================================================

def create_user_item_matrix(ratings):
    """Create user-item rating matrix"""
    
    # Create pivot table
    user_item_matrix = ratings.pivot_table(
        index='user_id',
        columns='item_id',
        values='rating'
    ).fillna(0)
    
    return user_item_matrix

def build_collaborative_filtering_model(ratings):
    """Build and train NMF collaborative filtering model"""
    
    print("\nBuilding Collaborative Filtering Model (NMF)...")
    
    # Create user-item matrix
    user_item_matrix = create_user_item_matrix(ratings)
    
    # Split data for evaluation
    train_ratings, test_ratings = sk_train_test_split(ratings, test_size=0.2, random_state=42)
    
    # Create train matrix
    train_matrix = create_user_item_matrix(train_ratings)
    
    # Ensure both matrices have same shape
    all_users = user_item_matrix.index
    all_items = user_item_matrix.columns
    
    train_matrix = train_matrix.reindex(index=all_users, columns=all_items, fill_value=0)
    
    # Train NMF model
    n_components = 20
    nmf_model = NMF(n_components=n_components, init='random', random_state=42, max_iter=200)
    user_features = nmf_model.fit_transform(train_matrix)
    item_features = nmf_model.components_
    
    # Reconstruct the full matrix
    predicted_ratings = np.dot(user_features, item_features)
    
    # Calculate RMSE on test set
    test_predictions = []
    test_actuals = []
    
    for _, row in test_ratings.iterrows():
        user_idx = list(all_users).index(row['user_id'])
        item_idx = list(all_items).index(row['item_id'])
        
        pred = predicted_ratings[user_idx, item_idx]
        # Clip predictions to rating range
        pred = np.clip(pred, 1, 5)
        
        test_predictions.append(pred)
        test_actuals.append(row['rating'])
    
    rmse = np.sqrt(mean_squared_error(test_actuals, test_predictions))
    print(f"Collaborative Filtering RMSE: {rmse:.4f}")
    
    # Store model components
    cf_model = {
        'user_features': user_features,
        'item_features': item_features,
        'user_ids': list(all_users),
        'item_ids': list(all_items),
        'predicted_matrix': predicted_ratings
    }
    
    return cf_model, train_matrix, test_ratings, rmse

# Train collaborative filtering model
cf_model, train_matrix, test_ratings, cf_rmse = build_collaborative_filtering_model(ratings)

# ===================================================================
# SECTION 6: Build Content-Based Filtering Model
# ===================================================================

def build_content_based_model(movies):
    """Build content-based filtering using genre similarity"""
    
    print("\nBuilding Content-Based Filtering Model...")
    
    # Create TF-IDF vectors from genres
    tfidf = TfidfVectorizer(stop_words='english')
    
    # Handle empty genres
    movies['genres'] = movies['genres'].fillna('')
    
    # Fit and transform genres
    tfidf_matrix = tfidf.fit_transform(movies['genres'])
    
    # Compute cosine similarity between all movies
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    print(f"Content-based model built successfully!")
    print(f"Similarity matrix shape: {cosine_sim.shape}")
    
    return cosine_sim, tfidf_matrix

# Build content-based model
content_similarity, tfidf_matrix = build_content_based_model(movies)

# ===================================================================
# SECTION 7: Dynamic Preference Adaptation
# ===================================================================

def calculate_temporal_weights(ratings_subset, decay_factor=0.95):
    """Calculate weights based on timestamp - recent ratings get higher weight"""
    
    if len(ratings_subset) == 0:
        return np.array([]), ratings_subset
    
    # Sort by timestamp
    ratings_sorted = ratings_subset.sort_values('timestamp')
    
    # Calculate exponential decay weights (recent items get higher weight)
    n_ratings = len(ratings_sorted)
    weights = np.array([decay_factor ** (n_ratings - i - 1) for i in range(n_ratings)])
    
    # Normalize weights to sum to 1
    weights = weights / weights.sum()
    
    return weights, ratings_sorted

def get_user_profile_with_recency(user_id, ratings, movies, content_similarity, decay_factor=0.95):
    """Get user profile weighted by recency of interactions"""
    
    # Get user's ratings
    user_ratings = ratings[ratings['user_id'] == user_id].copy()
    
    if len(user_ratings) == 0:
        return None
    
    # Calculate temporal weights
    weights, sorted_ratings = calculate_temporal_weights(user_ratings, decay_factor)
    
    # Create weighted profile based on rated items
    user_profile = np.zeros(len(movies))
    
    for idx, (_, row) in enumerate(sorted_ratings.iterrows()):
        item_idx = row['item_id'] - 1  # Convert to 0-indexed
        rating = row['rating']
        weight = weights[idx]
        
        # Weight by rating and recency
        user_profile[item_idx] += rating * weight
    
    return user_profile

# ===================================================================
# SECTION 8: Hybrid Recommendation System
# ===================================================================

def get_collaborative_scores(user_id, cf_model, item_ids):
    """Get collaborative filtering scores for items"""
    
    try:
        user_idx = cf_model['user_ids'].index(user_id)
        scores = []
        
        for item_id in item_ids:
            try:
                item_idx = cf_model['item_ids'].index(item_id)
                score = cf_model['predicted_matrix'][user_idx, item_idx]
                # Clip to rating range
                score = np.clip(score, 1, 5)
                scores.append(score)
            except ValueError:
                scores.append(3.0)  # Default score
        
        return np.array(scores)
    except ValueError:
        return np.ones(len(item_ids)) * 3.0  # Default scores for new users

def get_content_based_scores(user_id, ratings, movies, content_similarity, item_ids, decay_factor=0.95):
    """Get content-based scores for items using temporal weighting"""
    
    # Get user's rated items
    user_ratings = ratings[ratings['user_id'] == user_id]
    rated_items = set(user_ratings['item_id'].values)
    
    if len(rated_items) == 0:
        return np.zeros(len(item_ids))
    
    # Calculate temporal weights
    weights, sorted_ratings = calculate_temporal_weights(user_ratings, decay_factor)
    
    scores = []
    for item_id in item_ids:
        if item_id in rated_items:
            # Already rated, give low score
            scores.append(0)
        else:
            item_idx = item_id - 1  # Convert to 0-indexed
            
            # Calculate weighted similarity to all items user has rated
            similarity_sum = 0
            weight_sum = 0
            
            for weight_idx, (_, rated_row) in enumerate(sorted_ratings.iterrows()):
                rated_item = rated_row['item_id']
                rated_idx = rated_item - 1
                
                sim = content_similarity[item_idx, rated_idx]
                rating = rated_row['rating']
                temporal_weight = weights[weight_idx]
                
                similarity_sum += sim * rating * temporal_weight
                weight_sum += sim * temporal_weight
            
            if weight_sum > 0:
                scores.append(similarity_sum / weight_sum)
            else:
                scores.append(0)
    
    return np.array(scores)

def hybrid_recommend(user_id, ratings, movies, cf_model, content_similarity, 
                     n_recommendations=10, cf_weight=0.6, cb_weight=0.4, 
                     decay_factor=0.95):
    """
    Generate hybrid recommendations combining collaborative and content-based filtering
    with dynamic preference adaptation
    """
    
    # Get items user hasn't rated
    user_ratings = ratings[ratings['user_id'] == user_id]
    rated_items = set(user_ratings['item_id'].values)
    all_items = set(movies['item_id'].values)
    unrated_items = list(all_items - rated_items)
    
    if len(unrated_items) == 0:
        print(f"User {user_id} has rated all movies!")
        return pd.DataFrame()
    
    # Get collaborative filtering scores
    cf_scores = get_collaborative_scores(user_id, cf_model, unrated_items)
    
    # Get content-based scores with temporal weighting
    cb_scores = get_content_based_scores(user_id, ratings, movies, content_similarity, 
                                         unrated_items, decay_factor)
    
    # Normalize scores to 0-1 range
    if cf_scores.max() > cf_scores.min():
        cf_scores_norm = (cf_scores - cf_scores.min()) / (cf_scores.max() - cf_scores.min())
    else:
        cf_scores_norm = np.ones_like(cf_scores) * 0.5
    
    if cb_scores.max() > cb_scores.min():
        cb_scores_norm = (cb_scores - cb_scores.min()) / (cb_scores.max() - cb_scores.min())
    else:
        cb_scores_norm = np.ones_like(cb_scores) * 0.5
    
    # Combine scores using weighted hybrid approach
    hybrid_scores = cf_weight * cf_scores_norm + cb_weight * cb_scores_norm
    
    # Get top N recommendations
    top_indices = np.argsort(hybrid_scores)[::-1][:n_recommendations]
    top_items = [unrated_items[i] for i in top_indices]
    top_scores = [hybrid_scores[i] for i in top_indices]
    
    # Create recommendations dataframe
    recommendations = pd.DataFrame({
        'item_id': top_items,
        'hybrid_score': top_scores,
        'cf_score': [cf_scores_norm[i] for i in top_indices],
        'cb_score': [cb_scores_norm[i] for i in top_indices]
    })
    
    # Add movie titles
    recommendations = recommendations.merge(movies[['item_id', 'title', 'genres']], on='item_id')
    
    return recommendations

# ===================================================================
# SECTION 9: Recommendation Function with Examples
# ===================================================================

def display_user_history(user_id, ratings, movies, n_recent=5):
    """Display user's recent rating history"""
    
    user_ratings = ratings[ratings['user_id'] == user_id].copy()
    user_ratings = user_ratings.sort_values('timestamp', ascending=False).head(n_recent)
    user_ratings = user_ratings.merge(movies[['item_id', 'title', 'genres']], on='item_id')
    
    print(f"\n{'='*80}")
    print(f"User {user_id} - Recent Rating History (Most Recent First):")
    print(f"{'='*80}")
    
    for idx, row in user_ratings.iterrows():
        print(f"★ {row['rating']:.1f}/5.0 - {row['title']}")
        print(f"  Genres: {row['genres']}")
        print()

def get_recommendations_for_user(user_id, ratings, movies, cf_model, content_similarity,
                                 n_recommendations=10, cf_weight=0.6, cb_weight=0.4,
                                 decay_factor=0.95, show_history=True):
    """
    Complete recommendation pipeline for a user
    """
    
    # Check if user exists
    if user_id not in ratings['user_id'].values:
        print(f"User {user_id} not found in dataset!")
        return None
    
    # Show user history
    if show_history:
        display_user_history(user_id, ratings, movies, n_recent=5)
    
    # Generate recommendations
    recommendations = hybrid_recommend(user_id, ratings, movies, cf_model, content_similarity,
                                      n_recommendations, cf_weight, cb_weight, decay_factor)
    
    print(f"{'='*80}")
    print(f"Top {n_recommendations} Recommendations for User {user_id}")
    print(f"(CF Weight: {cf_weight}, CB Weight: {cb_weight}, Decay Factor: {decay_factor})")
    print(f"{'='*80}\n")
    
    for i, (idx, row) in enumerate(recommendations.iterrows()):
        print(f"{i+1}. {row['title']}")
        print(f"   Hybrid Score: {row['hybrid_score']:.4f} | CF: {row['cf_score']:.4f} | CB: {row['cb_score']:.4f}")
        print(f"   Genres: {row['genres']}")
        print()
    
    return recommendations

# ===================================================================
# SECTION 10: Evaluation Metrics
# ===================================================================

def calculate_precision_recall_at_k(user_id, recommendations, ratings, k=10, threshold=4.0):
    """
    Calculate Precision@K and Recall@K
    Relevant items are those the user would rate >= threshold
    """
    
    # Get user's actual high ratings (>= threshold)
    user_ratings = ratings[ratings['user_id'] == user_id]
    relevant_items = set(user_ratings[user_ratings['rating'] >= threshold]['item_id'].values)
    
    # Get top K recommended items
    recommended_items = set(recommendations.head(k)['item_id'].values)
    
    # Calculate intersection
    relevant_and_recommended = relevant_items.intersection(recommended_items)
    
    # Precision@K = (relevant items in top K) / K
    precision = len(relevant_and_recommended) / k if k > 0 else 0
    
    # Recall@K = (relevant items in top K) / (total relevant items)
    recall = len(relevant_and_recommended) / len(relevant_items) if len(relevant_items) > 0 else 0
    
    return precision, recall

def evaluate_recommendations(ratings, movies, cf_model, content_similarity, 
                             n_users=50, k=10, threshold=4.0):
    """
    Evaluate recommendation system on multiple users
    """
    
    print(f"\n{'='*80}")
    print(f"Evaluating Recommendation System on {n_users} random users")
    print(f"{'='*80}\n")
    
    # Sample random users
    sample_users = np.random.choice(ratings['user_id'].unique(), 
                                    size=min(n_users, len(ratings['user_id'].unique())), 
                                    replace=False)
    
    precisions = []
    recalls = []
    
    for user_id in sample_users:
        # Generate recommendations
        recs = hybrid_recommend(user_id, ratings, movies, cf_model, content_similarity, 
                               n_recommendations=k, cf_weight=0.6, cb_weight=0.4)
        
        if len(recs) > 0:
            # Calculate metrics
            precision, recall = calculate_precision_recall_at_k(user_id, recs, ratings, k, threshold)
            precisions.append(precision)
            recalls.append(recall)
    
    avg_precision = np.mean(precisions) if precisions else 0
    avg_recall = np.mean(recalls) if recalls else 0
    
    print(f"Average Precision@{k}: {avg_precision:.4f}")
    print(f"Average Recall@{k}: {avg_recall:.4f}")
    print(f"Collaborative Filtering RMSE: {cf_rmse:.4f}")
    
    return avg_precision, avg_recall

# Run evaluation
avg_precision, avg_recall = evaluate_recommendations(ratings, movies, cf_model, content_similarity, 
                                                     n_users=100, k=10, threshold=4.0)

# ===================================================================
# SECTION 11: Visualization
# ===================================================================

def visualize_recommendations(recommendations, title="Top Recommended Movies", filename="recommendations.png"):
    """Visualize top recommendations with scores"""
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Get top 10 for visualization
    top_recs = recommendations.head(10)
    
    # Create bar plot
    x_pos = np.arange(len(top_recs))
    
    bars = ax.barh(x_pos, top_recs['hybrid_score'], color='skyblue', edgecolor='navy', alpha=0.7)
    
    # Customize plot
    ax.set_yticks(x_pos)
    ax.set_yticklabels([t[:40] + '...' if len(t) > 40 else t 
                        for t in top_recs['title']], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('Hybrid Score', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    
    # Add value labels on bars
    for i, score in enumerate(top_recs['hybrid_score']):
        ax.text(score + 0.01, i, f"{score:.3f}", 
               va='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=100, bbox_inches='tight')
    print(f"✓ Saved: {filename}")
    plt.close()

def visualize_score_comparison(recommendations, filename="score_comparison.png"):
    """Compare CF vs CB scores for recommendations"""
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    top_recs = recommendations.head(10)
    x_pos = np.arange(len(top_recs))
    width = 0.35
    
    # Create grouped bar chart
    bars1 = ax.bar(x_pos - width/2, top_recs['cf_score'], width, 
                   label='Collaborative Filtering', color='coral', alpha=0.8)
    bars2 = ax.bar(x_pos + width/2, top_recs['cb_score'], width, 
                   label='Content-Based', color='lightgreen', alpha=0.8)
    
    # Customize
    ax.set_xlabel('Movie', fontsize=12, fontweight='bold')
    ax.set_ylabel('Normalized Score', fontsize=12, fontweight='bold')
    ax.set_title('Collaborative Filtering vs Content-Based Scores', fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"M{i+1}" for i in range(len(top_recs))], fontsize=10)
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=100, bbox_inches='tight')
    print(f"✓ Saved: {filename}")
    plt.close()

def visualize_temporal_weight_impact(user_id, ratings, movies, cf_model, content_similarity, filename="temporal_impact.png"):
    """Show how temporal weighting affects recommendations"""
    
    print(f"\n{'='*80}")
    print("Demonstrating Dynamic Preference Adaptation")
    print(f"{'='*80}\n")
    
    # Get recommendations with different decay factors
    decay_factors = [0.5, 0.8, 0.95, 1.0]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, decay in enumerate(decay_factors):
        recs = hybrid_recommend(user_id, ratings, movies, cf_model, content_similarity,
                               n_recommendations=5, decay_factor=decay)
        
        ax = axes[idx]
        top5 = recs.head(5)
        
        bars = ax.barh(range(len(top5)), top5['hybrid_score'], color='purple', alpha=0.6)
        ax.set_yticks(range(len(top5)))
        ax.set_yticklabels([t[:30] + '...' if len(t) > 30 else t 
                           for t in top5['title']], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel('Score', fontsize=10)
        ax.set_title(f'Decay Factor: {decay}\n{"(Equal weighting)" if decay == 1.0 else "(Recent bias)"}',
                    fontsize=11, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        
        for i, score in enumerate(top5['hybrid_score']):
            ax.text(score + 0.01, i, f'{score:.3f}', va='center', fontsize=8)
    
    plt.suptitle(f'Impact of Temporal Weighting on Recommendations (User {user_id})',
                fontsize=14, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(filename, dpi=100, bbox_inches='tight')
    print(f"✓ Saved: {filename}")
    plt.close()

def plot_similarity_heatmap(movies, content_similarity, sample_size=20, filename="similarity_heatmap.png"):
    """Plot similarity heatmap for sample movies"""
    
    # Sample random movies
    sample_indices = np.random.choice(len(movies), size=min(sample_size, len(movies)), replace=False)
    sample_movies = movies.iloc[sample_indices]
    
    # Get similarity submatrix
    sim_matrix = content_similarity[np.ix_(sample_indices, sample_indices)]
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    im = ax.imshow(sim_matrix, cmap='YlOrRd', aspect='auto', interpolation='nearest')
    
    # Set ticks and labels
    ax.set_xticks(np.arange(len(sample_indices)))
    ax.set_yticks(np.arange(len(sample_indices)))
    
    movie_labels = [t[:20] + '...' if len(t) > 20 else t 
                   for t in sample_movies['title']]
    
    ax.set_xticklabels(movie_labels, rotation=90, ha='right', fontsize=8)
    ax.set_yticklabels(movie_labels, fontsize=8)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Cosine Similarity', rotation=270, labelpad=20, fontsize=11, fontweight='bold')
    
    ax.set_title('Content-Based Similarity Heatmap (Sample Movies)', 
                fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=100, bbox_inches='tight')
    print(f"✓ Saved: {filename}")
    plt.close()

# ===================================================================
# SECTION 12: Example Usage and Testing
# ===================================================================

print(f"\n{'='*80}")
print("EXAMPLE USAGE: GENERATING RECOMMENDATIONS")
print(f"{'='*80}\n")

# Test with a random user
np.random.seed(42)
test_user_id = np.random.choice(ratings['user_id'].unique())
print(f"Selected random test user: {test_user_id}\n")

# Generate recommendations
test_recommendations = get_recommendations_for_user(
    user_id=test_user_id,
    ratings=ratings,
    movies=movies,
    cf_model=cf_model,
    content_similarity=content_similarity,
    n_recommendations=10,
    cf_weight=0.6,
    cb_weight=0.4,
    decay_factor=0.95,
    show_history=True
)

# Visualize recommendations
print("\nGenerating visualizations...")
visualize_recommendations(test_recommendations, f"Top 10 Recommendations for User {test_user_id}")

# Compare CF vs CB scores
visualize_score_comparison(test_recommendations)

# Show temporal weight impact
visualize_temporal_weight_impact(test_user_id, ratings, movies, cf_model, content_similarity)

# Plot similarity heatmap
print("\nGenerating similarity heatmap...")
plot_similarity_heatmap(movies, content_similarity, sample_size=15)

# ===================================================================
# SECTION 13: Testing Different Configurations
# ===================================================================

print(f"\n{'='*80}")
print("TESTING DIFFERENT HYBRID CONFIGURATIONS")
print(f"{'='*80}\n")

# Test different weight combinations
weight_configs = [
    (0.7, 0.3, "CF-Heavy"),
    (0.6, 0.4, "Balanced"),
    (0.3, 0.7, "CB-Heavy")
]

for cf_w, cb_w, config_name in weight_configs:
    print(f"\n{config_name} Configuration (CF: {cf_w}, CB: {cb_w}):")
    print("-" * 60)
    
    recs = hybrid_recommend(test_user_id, ratings, movies, cf_model, content_similarity,
                           n_recommendations=5, cf_weight=cf_w, cb_weight=cb_w)
    
    for i, (idx, row) in enumerate(recs.iterrows()):
        print(f"  {i+1}. {row['title']}")
    print()

# ===================================================================
# FINAL SUMMARY
# ===================================================================

print(f"\n{'='*80}")
print("PREFERENCEPULSE SYSTEM SUMMARY")
print(f"{'='*80}\n")

print(f"✓ Dataset: MovieLens 100k")
print(f"✓ Total Ratings: {len(ratings):,}")
print(f"✓ Total Movies: {len(movies):,}")
print(f"✓ Total Users: {len(users):,}")
print(f"\n✓ Collaborative Filtering (NMF) RMSE: {cf_rmse:.4f}")
print(f"✓ Average Precision@10: {avg_precision:.4f}")
print(f"✓ Average Recall@10: {avg_recall:.4f}")
print(f"\n✓ Hybrid System: Collaborative (NMF) + Content-Based (TF-IDF)")
print(f"✓ Dynamic Adaptation: Temporal weighting with exponential decay")
print(f"✓ Default Configuration: 60% CF + 40% CB, Decay Factor = 0.95")

print(f"\n{'='*80}")
print("✓ System ready! Generated 4 visualization files:")
print("  - recommendations.png")
print("  - score_comparison.png")
print("  - temporal_impact.png")
print("  - similarity_heatmap.png")
print(f"{'='*80}\n")

print("SUCCESS! PreferencePulse recommender system executed successfully!")
print("\nTo get recommendations for any user, use:")
print("get_recommendations_for_user(user_id, ratings, movies, cf_model, content_similarity)")
