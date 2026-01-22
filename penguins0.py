import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# 시드 고정
torch.manual_seed(2)
np.random.seed(2)

# 1. 데이터 로드 및 전처리 (Keras 코드와 동일)
data = pd.read_csv("./data/penguins.csv")

# 결측치 제거
data = data.dropna(axis=0)
# 자기 데이터를 직접 변경하는 것보다 새로 만드는 게 더 빠름
# inplace 속성 =True 리턴값 안받는 경우 있었으나, 지금은 무조건 return 받음(???)
# 암튼 변수를 새로 자신업데이트하는 게 좋다는 것 같다

# 특성(X)과 타겟(y) 분리
X = data.iloc[:, 1:]
y = data.iloc[:, 0]

# 특성(X) 원핫인코딩 (이 데이터셋의 X는 모두 숫자이므로 사실상 스킵됨)
X = pd.get_dummies(X) # pd.get_dummies() : 모든 필드에, 문자열이면 모두 원핫인코딩 한번에
print(X[:10])

# 타겟(y)을 숫자로 인코딩 (PyTorch의 CrossEntropyLoss는 정수 인코딩된 타겟을 사용)
# Adelie: 0, Chinstrap: 1, Gentoo: 2
target_names = y.unique() #유일한값 알아내기 
target_map = {name: i for i, name in enumerate(target_names)}  #값 변환
y_encoded = y.map(target_map)

print(X[:10])
print(y_encoded[:10])

# 학습/테스트 데이터 분리
X_train, X_test, y_train_encoded, y_test_encoded = train_test_split(
    X, y_encoded, random_state=0, test_size=0.2 ) 

# 스케일링
scalar = StandardScaler()
X_train_scaled = scalar.fit_transform(X_train)
X_test_scaled = scalar.transform(X_test)

#print(y_train_encoded)  y_train_encoded -인덱스와 
# 2. PyTorch 텐서로 변환
# PyTorch는 numpy 배열이나 list 대신 텐서를 사용합니다.
X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train_encoded.values, dtype=torch.long) 
# CrossEntropyLoss를 위해 long 타입 사용
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test_encoded.values, dtype=torch.long)

# DataLoader 생성 (배치 학습을 위해 데이터셋과 로더 생성)
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

batch_size = 100
train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

# 3. PyTorch 모델 정의
# nn.Module을 상속받아 모델 클래스를 정의합니다.
class PenguinClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(PenguinClassifier, self).__init__()
        # 입력층(4) -> 히든층(16) -> 히든층(16) -> 출력층(3)
        self.layer_1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.layer_2 = nn.Linear(hidden_size, hidden_size)
        self.layer_out = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = self.layer_1(x)
        x = self.relu(x)
        x = self.layer_2(x)
        x = self.relu(x)
        x = self.layer_out(x) # Softmax는 손실 함수인 CrossEntropyLoss에 포함되어 별도로 명시하지 않음
        return x

# # 모델 초기화
input_size = X_train_tensor.shape[1] # 4 (4개 열)
# X_train_tensor : numpy타입임. shape을 튜플로 내보내 축의 크기를 반환
hidden_size = 16
num_classes = len(target_names) # 3
model = PenguinClassifier(input_size, hidden_size, num_classes) # 인스턴스 생성

# # 4. 손실 함수 및 옵티마이저 설정
# # CrossEntropyLoss는 내부적으로 Softmax와 Negative Log Likelihood Loss를 결합합니다.
criterion = nn.CrossEntropyLoss()
# Keras 코드와 동일하게 SGD 옵티마이저 사용
optimizer = optim.SGD(model.parameters(), lr=0.01) # 학습률(lr)은 임의로 0.01 설정

# 5. 모델 학습 (Training Loop)
epochs = 50
print("\n--- 모델 학습 시작 (PyTorch) ---")

for epoch in range(epochs):
    model.train() # 모델을 학습 모드로 설정
    for X_batch, y_batch in train_loader:
        # 1. 기울기 초기화
        optimizer.zero_grad()
        
        # 2. 순전파 (Forward Pass)
        y_pred = model(X_batch) # forward 호출
        
        # 3. 손실 계산
        loss = criterion(y_pred, y_batch)
        
        # 4. 역전파 (Backward Pass)
        loss.backward()
        
        # 5. 가중치 업데이트
        optimizer.step()
        
    # 에포크마다 학습 손실 출력 (선택 사항)
    print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

print("--- 모델 학습 완료 ---")

# 6. 모델 평가 (Evaluation)
# 정확도 계산 함수
def evaluate_model(model, data_loader):
    model.eval() # 모델을 평가 모드로 설정
    total_loss = 0
    correct_predictions = 0
    total_samples = 0
    
    # with : 안에있는 코드들에 대해 하나로 간다??? 암튼 안에 있는 애들 전체에 적용시키는 것 같음
    with torch.no_grad(): # 평가 시에는 기울기 계산을 하지 않아 메모리를 절약합니다.
        for X_batch, y_batch in data_loader:
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            total_loss += loss.item()
            
            # 예측값: 가장 높은 확률을 가진 클래스 인덱스
            _, predicted = torch.max(y_pred.data, 1) 
            
            total_samples += y_batch.size(0)
            correct_predictions += (predicted == y_batch).sum().item()
            
    avg_loss = total_loss / len(data_loader)
    accuracy = correct_predictions / total_samples
    return avg_loss, accuracy

# 훈련셋 평가
train_loss, train_acc = evaluate_model(model, train_loader)
print(f"훈련셋 손실 {train_loss:.4f} 정확도 {train_acc:.4f}")

# 테스트셋 평가
test_loss, test_acc = evaluate_model(model, test_loader)
print(f"테스트셋 손실 {test_loss:.4f} 정확도 {test_acc:.4f}")

# 예측하기 예시
model.eval()
with torch.no_grad():
    test_output = model(X_test_tensor)
    _, predicted_classes = torch.max(test_output.data, 1)
print("\n테스트셋 첫 10개 예측 클래스 (인덱스):", predicted_classes[:10].tolist())
print("테스트셋 첫 10개 실제 클래스 (인덱스):", y_test_tensor[:10].tolist())
# 실제 종 이름으로 변환하려면 target_names 배열 사용: target_names[predicted_classes.tolist()]


