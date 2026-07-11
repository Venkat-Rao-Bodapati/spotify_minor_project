import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


df=pd.read_csv("spotify.csv")

#remove duplicates
df.drop_duplicates(inplace=True)
df_original = df.copy()

#handling missing values

df.replace(r'^\s*$', np.nan, regex=True, inplace=True)
#numerical values
num_col=df.select_dtypes(include=["int64","float64"]).columns
for col in num_col:
    df[col]=df[col].fillna(df[col].median())

#categorial values
cat_col=df.select_dtypes(include=['object','string']).columns
for col in cat_col:
    df[col]=df[col].fillna(df[col].mode()[0])

#Playlist Genre Distribution (Count Plot)
sns.countplot(data=df, x="playlist_genre")

plt.title("Playlist Genre Distribution")
plt.xticks(rotation=45)

plt.show()

#top 10 playlist names
plt.figure(figsize=(12,6))

df["playlist_name"].value_counts().head(10).plot(kind="bar")

plt.title("Top 10 Playlist Names")
plt.xlabel("Playlist Name")
plt.ylabel("Number of Songs")

plt.show()

#labelencoder
le=LabelEncoder()
df["track_artist"]=le.fit_transform(df["track_artist"])
df["playlist_name"]=le.fit_transform(df["playlist_name"])
df["playlist_genre"]=le.fit_transform(df["playlist_genre"])
df["playlist_subgenre"]=le.fit_transform(df["playlist_subgenre"])


#StandardScaler
scaler=StandardScaler()
features = ["track_popularity","danceability","energy","key","loudness","mode","speechiness","acousticness","instrumentalness","liveness","valence","tempo","duration_ms"]
df[features] = scaler.fit_transform(df[features])

#histogram
df[features].hist(figsize=(15,12), bins=20)
plt.suptitle("Distribution of Numerical Features")
plt.tight_layout()
plt.show()

#boxplot
plt.figure(figsize=(18,8))
df[features].boxplot()
plt.xticks(rotation=45)
plt.title("Box Plot of Numerical Features")
plt.show()

plt.figure(figsize=(8,5))





#correlation heatmap
plt.figure(figsize=(14,10))

sns.heatmap(
    df[features].corr(),
    annot=True,
    cmap="coolwarm",
    linewidths=0.5
)

plt.title("Correlation Heatmap")

plt.show()

#scatterplot
plt.figure(figsize=(8,6))

plt.scatter(df["danceability"], df["energy"])

plt.xlabel("Danceability")
plt.ylabel("Energy")
plt.title("Danceability vs Energy")

plt.show()

#pairplot

sns.pairplot(
    df[
        [
            "danceability",
            "energy",
            "valence",
            "tempo"
        ]
    ]
)

plt.show()

#elbow method

wcss = []

for i in range(1, 11):
    kmeans = KMeans(
        n_clusters=i,
        init="k-means++",
        random_state=42,
        n_init=10
    )

    kmeans.fit(df[features])

    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8,5))

plt.plot(range(1,11), wcss, marker='o')

plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")

plt.show()

#training the kmeans

kmeans = KMeans(
    n_clusters=5,
    init="k-means++",
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(df[features])

print(df["Cluster"].value_counts())

pca = PCA(n_components=2)

pca_features = pca.fit_transform(df[features])

df["PCA1"] = pca_features[:, 0]
df["PCA2"] = pca_features[:, 1]

plt.figure(figsize=(10,7))

sns.scatterplot(
    x="PCA1",
    y="PCA2",
    hue="Cluster",
    palette="Set1",
    data=df
)

plt.title("Spotify Song Clusters (PCA)")
plt.show()

# Silhouette Score
score = silhouette_score(df[features], df["Cluster"])
print("Silhouette Score:", score)

# Copy cluster labels to the original dataset
df_original["Cluster"] = df["Cluster"]

# Recommendation Function
def recommend(cluster):
    return df_original[df_original["Cluster"] == cluster][
        ["track_name", "track_artist", "playlist_genre"]
    ].head(10)

# Example: Recommend songs from Cluster 2
print(recommend(2))

df_original.to_csv("spotify_clustered.csv", index=False)