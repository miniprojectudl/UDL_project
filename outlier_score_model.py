from sklearn.cluster import MiniBatchKMeans
import torch

from model_cnn import BCNN_feature_extractor

class OutlierScorer:
    def __init__(self, n_clusters=10, weights_file='feature_extractor.pth'):
        self.kmeans = MiniBatchKMeans(n_clusters=n_clusters)
        self.feature_extractor = BCNN_feature_extractor()
        self.feature_extractor.load_state_dict(torch.load(weights_file))

    def update_device(self, device):
        self.feature_extractor = self.feature_extractor.to(device)


    def train(self, embeddings):
        self.kmeans.fit(embeddings)
    
    def compute_scores(self, embeddings):
        cluster_centers = self.kmeans.cluster_centers_
        
        labels = self.kmeans.predict(embeddings)
        distances = torch.linalg.norm(embeddings - cluster_centers[labels], axis=1)
        
        return distances / distances.max()