import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import seaborn as sns

# Configurer un style pour les graphiques
sns.set_theme(style="whitegrid", palette="muted")

# Charger le fichier CSV
df = pd.read_csv('data,/Mall_Customers.csv')

# Extraire les colonnes ' Age ' et ' Annual Income (k$) '
data = df[['Age', 'Annual Income (k$)']]

# Étape 1 : Visualiser les données initiales (sans clustering)
plt.figure(figsize=(8, 6))
plt.scatter(data['Age'], data['Annual Income (k$)'], color='gray', alpha=0.7, edgecolors='k', s=50)
plt.title("Données sans clustering", fontsize=16, fontweight='bold')
plt.xlabel("Age", fontsize=12)
plt.ylabel("Annual Income (k$)", fontsize=12)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

# Normaliser les données pour K-Means
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data)

# Étape 2 : Trouver le nombre optimal de clusters (méthode Elbow)
inertia = []
k_values = range(1, 11)  # Tester k de 1 à 10

for k in k_values:
    kmeans = KMeans(n_clusters=k, random_state=0)
    kmeans.fit(data_scaled)
    inertia.append(kmeans.inertia_)

# Visualiser la méthode Elbow
plt.figure(figsize=(8, 6))
plt.plot(k_values, inertia, marker='o', linestyle='--', color='blue', markersize=10)
plt.title("Méthode Elbow pour déterminer k", fontsize=16, fontweight='bold')
plt.xlabel("Nombre de clusters (k)", fontsize=12)
plt.ylabel("Inertie intra-cluster", fontsize=12)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

# Étape 3 : Appliquer K-Means avec le nombre optimal de clusters (choisir k visuellement)
k_optimal = 4  # À modifier selon le graphe Elbow
kmeans = KMeans(n_clusters=k_optimal, random_state=0)
kmeans.fit(data_scaled)


# Ajouter les labels des clusters au DataFrame
df['Cluster'] = kmeans.labels_

# Étape 4 : Visualiser les clusters
plt.figure(figsize=(8, 6))
colors = sns.color_palette("bright", k_optimal)  # Palette de couleurs
for i in range(k_optimal):
    cluster_data = df[df['Cluster'] == i]
    plt.scatter(cluster_data['Age'], cluster_data['Annual Income (k$)'], 
                color=colors[i], label=f'Cluster {i}', alpha=0.8, edgecolors='k', s=80)

# Ajouter les centroïdes
centers = scaler.inverse_transform(kmeans.cluster_centers_)
plt.scatter(centers[:, 0], centers[:, 1], color='black', marker='X', s=200, label='Centroids')

# Configuration du graphique
plt.title(f"Résultats du clustering K-Means (k={k_optimal})", fontsize=16, fontweight='bold')
plt.xlabel('Age', fontsize=12)
plt.ylabel('Annual Income (k$)', fontsize=12)
plt.legend(fontsize=10, title="Clusters", title_fontsize=12)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()