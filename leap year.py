import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np
import sys

# ⭐️ 1. 윤년 데이터 생성 (1년 ~ 2025년)
def isLeap(year):
    """윤년 여부 (1: 윤년, 0: 평년)"""
    if year % 4 == 0 and year % 100 != 0 or year % 400 == 0:
        return 1
    return 0

X = [] 
y = [] 
for i in range(1, 5000):
    X.append(i)
    y.append(isLeap(i))

# 2. NumPy 배열 변환 및 2D 형태 변환
X = np.array(X).reshape(-1, 1) # (2025, 1) 형태로 변환
y = np.array(y)               # (2025,) 형태로 변환

# 3. 훈련셋과 테스트셋 분리
train_data, test_data, train_labels, test_labels = train_test_split(
    X, y, random_state=1, test_size=0.2)

# 4. 데이터 스케일링 (StandardScaler)
scalar = StandardScaler()
train_data = scalar.fit_transform(train_data) # 훈련 데이터로 통계 학습 및 변환
test_data = scalar.transform(test_data)       # 테스트 데이터 변환

# 5. PyTorch Tensor 변환 및 DataLoader 생성
# 케라스, 머신러닝은 출력 데이터를 보통 1차원으로, 케라스는 원핫인코딩.
# 파이토치 텐서에서는 y도 2차원으로 변환
# 입력 데이터는 float32, 레이블(0 또는 1)은 이진 분류이므로 float32 사용
X_train_tensor = torch.tensor(train_data, dtype=torch.float32)
y_train_tensor = torch.tensor(train_labels, dtype=torch.float32).unsqueeze(1) # [N, 1] 형태로 변환 (2차원으로 변환)
X_test_tensor = torch.tensor(test_data, dtype=torch.float32)
y_test_tensor = torch.tensor(test_labels, dtype=torch.float32).unsqueeze(1)    # [N, 1] 형태로 변환 (2차원으로 변환)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
BATCH_SIZE = 128
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

# ⭐️ 장치 설정 (GPU 사용 가능 시 CUDA, 아니면 CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"사용 장치: {device}")

class LeapYearNet(nn.Module):
    def __init__(self, input_size):
        super(LeapYearNet, self).__init__()
        
        # 첫 번째 은닉층 (64 뉴런, ReLU)
        self.fc1 = nn.Linear(input_size, 64)
        
        # 두 번째 은닉층 (32 뉴런, ReLU)
        self.fc2 = nn.Linear(64, 32)
        
        # 출력층 (1 뉴런, Sigmoid 활성화 함수)
        # 이진 분류를 위해 Sigmoid를 사용하여 0과 1 사이의 확률 출력
        self.fc3 = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.sigmoid(self.fc3(x)) # 최종 출력은 0~1 사이의 확률
        return x

# 모델 인스턴스화
INPUT_SIZE = train_data.shape[1] # 1 (연도)
model = LeapYearNet(INPUT_SIZE).to(device)

# 손실 함수 (Loss Function): 이진 분류에 적합한 Binary Cross Entropy
criterion = nn.BCELoss() 

# 최적화 함수 (Optimizer): Keras와 유사하게 RMSprop 사용
LEARNING_RATE = 0.001
optimizer = optim.RMSprop(model.parameters(), lr=LEARNING_RATE)

NUM_EPOCHS = 10 # Keras 코드와 동일하게 10 에포크 설정

# --- 모델 학습 시작 ---
model.train() # 모델을 학습 모드로 설정
print("\n--- PyTorch 모델 학습 시작 ---")

for epoch in range(NUM_EPOCHS):
    for inputs, labels in train_loader:
        # 데이터 장치로 이동
        inputs, labels = inputs.to(device), labels.to(device)
        
        # 1. 경사 초기화
        optimizer.zero_grad()

        # 2. 정방향 전파 및 손실 계산
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        # 3. 오차 역전파 및 가중치 업데이트
        loss.backward()
        optimizer.step()

    print(f'Epoch [{epoch+1}/{NUM_EPOCHS}], Loss: {loss.item():.4f}')

print("--- 모델 학습 완료 ---")

def evaluate_model(model, X_tensor, y_tensor, criterion):
    model.eval() # 평가 모드 설정
    with torch.no_grad():
        X_tensor, y_tensor = X_tensor.to(device), y_tensor.to(device)
        
        # 예측 수행
        outputs = model(X_tensor)
        
        # 손실 계산
        loss = criterion(outputs, y_tensor).item()
        
        # 예측 확률을 이진값(0 또는 1)으로 변환 (0.5 기준)
        predicted = (outputs >= 0.5).float() 
        
        # 정확도 계산
        correct = (predicted == y_tensor).sum().item()
        accuracy = correct / y_tensor.size(0)
        
        return loss, accuracy, outputs

# 훈련셋 평가
train_loss, train_acc, _ = evaluate_model(model, X_train_tensor, y_train_tensor, criterion)
print(f"\n훈련셋 손실: {train_loss:.4f}, 훈련셋 정확도: {train_acc:.4f}")

# 테스트셋 평가 (일반화 성능 확인)
test_loss, test_acc, predict_proba_tensor = evaluate_model(model, X_test_tensor, y_test_tensor, criterion)
print(f"테스트셋 손실: {test_loss:.4f}, 테스트셋 정확도: {test_acc:.4f}")

# --- 예측 결과 확인 ---
print("\n--- 모델 예측 결과 ---")
# 테스트 데이터의 예측 확률 상위 10개
predict_proba = predict_proba_tensor.cpu().numpy().flatten()
print(f"예측 확률 상위 10개: {predict_proba[:10]}")

# 예측값 (0 또는 1)과 실제 레이블 비교
predictions = (predict_proba >= 0.5).astype(int)
print(f"예측값 상위 10개 (0 또는 1): {predictions[:10]}")
print(f"실제 레이블 상위 10개: {test_labels[:10]}")


