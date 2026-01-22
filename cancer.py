import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np

# 1. 데이터 준비
# scikit-learn에서 유방암 데이터셋 불러오기
cancer = load_breast_cancer()
X = cancer.data   # 30개의 특성
y = cancer.target # 0: 악성(Malignant), 1: 양성(Benign)

# 데이터 표준화
# 신경망 학습을 위해 각 특성의 평균을 0, 분산을 1로 만듭니다.
scaler = StandardScaler()
X = scaler.fit_transform(X)

# 학습(train) 데이터와 테스트(test) 데이터로 분리
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
# stratify=y : 불균등 데이터의 비율을 유지해서 분리시킴. 불균등에서는 꼭 하기!!


# NumPy 배열을 PyTorch 텐서로 변환
# y_train, y_test는 이진 분류이므로 float32로 변환 후 손실 함수에서 처리
# numpy reshape -> pytorch view # 딥러닝에 맞게 2차원 배열로?
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32).view(-1, 1) # 이진 분류를 위해 shape 변경
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

# 텐서 데이터셋 및 데이터로더 생성
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# GPU 사용 설정
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 2. 모델 정의 (다층 퍼셉트론, MLP)
# 유방암 데이터는 30개의 특성을 가지므로 입력 레이어는 30개 노드,
# 양성/악성 2가지로 분류하므로 출력 레이어는 1개 노드를 가집니다.
class CancerClassifier(nn.Module):
    def __init__(self):
        super(CancerClassifier, self).__init__()
        # 암환자 feature 30개, 은닉층 숫자 내맘대루
        self.fc1 = nn.Linear(30, 64)  # 입력(30) -> 은닉층(64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 32)  # 은닉층(64) -> 은닉층(32)
        self.fc3 = nn.Linear(32, 1)   # 은닉층(32) -> 출력(1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return x

# 모델, 손실 함수, 옵티마이저 초기화
model = CancerClassifier().to(device)
# 이진 분류를 위한 손실 함수: BCEWithLogitsLoss (Sigmoid + Binary Cross Entropy)
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 3. 모델 학습
def train_model(epochs):
    model.train()  # 학습 모드
    for epoch in range(epochs):
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()  # 그라디언트 초기화
            outputs = model(inputs) # 순전파
            loss = criterion(outputs, labels) # 손실 계산
            loss.backward() # 역전파
            optimizer.step() # 가중치 업데이트
        
        # 에포크마다 손실 출력
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')
    print('학습 완료!')

# 4. 모델 평가
def evaluate_model():
    model.eval()  # 평가 모드
    with torch.no_grad(): # 그라디언트 계산 비활성화
        correct = 0
        total = 0
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            
            # Sigmoid 함수를 적용하여 0 또는 1로 분류
            predicted = torch.round(torch.sigmoid(outputs))
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        accuracy = 100 * correct / total
        print(f'테스트 데이터셋 정확도: {accuracy:.2f}%')

# 학습 및 평가 실행
if __name__ == '__main__':
    train_model(epochs=100)
    evaluate_model()