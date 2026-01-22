import torch  # PyTorch의 메인 라이브러리
import torch.nn as nn  # PyTorch의 신경망(Network)을 만드는 모듈
import torch.optim as optim  # PyTorch의 최적화(Optimizer) 모듈
from torch.utils.data import TensorDataset, DataLoader  # PyTorch의 데이터 로딩 유틸리티
# TensorDataset: 입력X, 라벨y를 한 쌍(dataset)으로 묶어주는 클래스
# DataLoader: batch단위로 데이터 불러오기
import numpy as np # 파이썬에서 수학 및 array 연산을 위한 라이브러리

# 1. 윤년 데이터 준비

def is_leap(year):
    return int(((year%4 == 0) & (year%100 != 0))| (year%400 == 0))
# 윤년 규칙에 해당되면 True, 미해당이면 False 반환

X_train = np.arange(1, 4001).reshape(-1,1).astype(np.float32) # 딥러닝에 맞게 2차원으로 reshape, float32
X_test = np.arange(4001, 5001).reshape(-1,1).astype(np.float32)
y_train = np.array([is_leap(y) for y in np.arange(1, 4001)], dtype=np.float32) # y는 1차원 배열이니까 X_train(2차원) 쓰면 안되는군..
y_test = np.array([is_leap(y) for y in np.arange(4001, 5001)], dtype=np.float32)

# torch.tensor() : NumPy 배열을 PyTorch 텐서로 변환, 딥러닝 프레임워크가 이해할 수 있는 자료형
# 딥러닝에서는 float32가 표준
# 이진분류 손실함수를 쓸 거기 때문에 y도 long타입이 아닌 float32로 통일

X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

# 텐서 데이터셋 및 데이터로더 생성
#NumPy 배열인 데이터를 PyTorch가 처리할 수 있는 torch.tensor로 변환하고, 
# 이를 TensorDataset과 DataLoader로 묶습니다. DataLoader는 데이터를 
# 미니배치(mini-batch) 단위로 묶어 효율적으로 모델에 전달하는 역할을 합니다.

# TensorDataset: X와 y를 한 쌍으로 묶어서 PyTorch가 이해하기 쉬운 형태로 만드는 클래스
# DataLoader: PyTorch의 데이터 공급장치(이터레이터 역할), batch단위로 가져와 epoch마다 순서를 섞고(shuffle), 미니배치 가능하게
# train set은 shuffle 가능, test set은 shuffle 안 됨.
# batch_size는 보통 2의 배수로 설정

train_dataset = TensorDataset(X_train_tensor, y_train_tensor) 
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# 2. 모델 정의 (다층 퍼셉트론, MLP)
# 윤년 구하는 구조는 연도 1개 입력 -> 입력 노드 1개
# 이진분류니까 출력 1개 갠춘 -> 출력 노드 1개
#LeapYear는 nn.Module을 상속받아 신경망 모델을 정의

# 첫번째 레이어 입력 개수 : 1
# 마지막 레이어 출력 개수 : 1
# 신경망 설계 : 클래스 생성하여 사용.
# 파이토치가 만든 nn.Module 클래스를 상속받아서 만든다.


class LeapYear(nn.Module):
    def __init__(self):
        super(LeapYear, self).__init__() #부모 생성자 호출하기(nn.Module 초기화 메서드 호출)
        self.fc1 = nn.Linear(1, 32)  # 입력(1) -> 은닉층(32), 은닉층 수는 내맘대루(이만큼 학습함)
        self.relu = nn.ReLU() #활성화 함수 #비선형성 부여하여 딥러닝이 단순선형모델이 아니게 함
        self.fc2 = nn.Linear(32, 32) # 은닉층(32) -> 은닉층(32) # 은닉층 하나 더 만들기
        self.fc3 = nn.Linear(32, 1)  # 은닉층(32) -> 출력(1)
# 부모한테 있는 함수를 재정의 - 학습루틴 / 히든레이어 넣뺏 통해서 제어
    def forward(self, x): # 신경망의 순전파(Forward Propagation) 과정 정의
        x = self.fc1(x) # 입력레이어
        x = self.relu(x) # 활성화함수
        x = self.fc2(x) # 히든레이어
        x = self.relu(x) # 활성화함수
        x = self.fc3(x)  #소프트맥스함수 쓰는지 안쓰는지 머름;;안쓰겟지머
        return x
    

# 모델, 손실 함수, 옵티마이저 초기화
model = LeapYear() # 방금 정의한 신경망 모델 LeapYear의 인스턴스 생성
criterion = nn.BCEWithLogitsLoss() # 이진분류 손실함수
optimizer = optim.Adam(model.parameters(), lr=0.01)


# 3. 모델 학습 
def train_model(epochs): # 학습을 수행하는 함수 정의, epochs: 몇 번 동안 모델학습할 건지
    for epoch in range(epochs): # 전체 데이터를 epochs번 학습
        for inputs, labels in train_loader: # train loader가 데이터셋을 batch 단위로 잘라서 제공
            # inputs: X batch(배치크기, feature수), labels: y batch(배치크기,)
            optimizer.zero_grad()  # 그라디언트 초기화
            # backward()하면 gradient가 더해지기 때문에 매 batch마다 gradient를 0으로 리셋
            outputs = model(inputs).squeeze() # 순전파, forward 함수 호출.
            # squeeze() : 이진분류니까 (batch,1)->(batch,)로 reshape
            # 모델에 input(batch)를 넣어서 예측값(logits)을 계산, 마지막 layer 출력(logits)을 outputs에 저장
            loss = criterion(outputs, labels) # 손실 계산
            # criterion: nn.BCEWithLogitsLoss() # 이진분류 손실함수 쓰는 중
            loss.backward() # 역전파
            # 손실을 줄이기 위해 각 파라미터(weight, bias)가 얼마나 영향을 미치는지 gradient(미분값)를 계산
            optimizer.step() # 가중치 업데이트
            # 방금 계산된 gradient를 기반으로 Adam optimizer가 파라미터 업데이트(loss가 감소하도록 weight 조정)
            
            # 한 batch마다 이 단계를 거치고, 모든 batch를 다 거치면 epoch 1번

        # 에포크마다 손실 출력
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}') 
        # loss.item(): 텐서를 파이썬숫자(float)으로 바꾸는 함수
        # 이 과정을 epochs 번 반복
    print('학습 완료!')

# 4. 모델 평가 (학습 데이터셋 포함)
def evaluate_model():
    model.eval()  # 모델을 평가 모드로 전환
    with torch.no_grad(): # 그라디언트 계산 비활성화(평가 단계에서는 backprop 필요X)
        
        # 학습 데이터셋 정확도 계산
        correct_train = 0 # 맞춘 개수, 변수 초기화
        total_train = 0 # 전체 샘플 수, 변수 초기화
        for inputs, labels in train_loader: # train loader loop, batch 단위로 input, label 제공
            outputs = model(inputs).squeeze() # (batch,)형태로 reshape
            probs = torch.sigmoid(outputs) # 이진분류니까 시그모이드로 확률기반으로 양끝값에 수렴시킴
            predicted = (probs >= 0.5).float() # 다중분류에선 max였는디 이진이니까 시그모이드를 믿겠음.
            total_train += labels.size(0) # batch 크기
            correct_train += (predicted == labels).sum().item() # 맞춘 개수만 더하기
        
        accuracy_train = 100 * correct_train / total_train # 맞춘 개수 / 샘플(batch) 개수 = 정확도
        print(f'훈련 데이터셋 정확도: {accuracy_train:.2f}%')
        
        # 테스트 데이터셋 정확도 계산
        correct_test = 0
        total_test = 0
        for inputs, labels in test_loader:
            outputs = model(inputs).squeeze()
            probs = torch.sigmoid(outputs)
            predicted =  (probs >= 0.5).float()
            total_test += labels.size(0)
            correct_test += (predicted == labels).sum().item()
        
        accuracy_test = 100 * correct_test / total_test
        print(f'테스트 데이터셋 정확도: {accuracy_test:.2f}%')


# 학습 및 평가 실행
if __name__ == '__main__':
    # 파일을 python 파일이름.py 이렇게 실행하면 파이썬은 자동으로 이 파일의 __name__을 '__main__'으로 설정
    # 모듈 import가 아닌, 직접 이 파일을 실행했을 때만 학습/평가할 수 있도록 메인 진입점 지정
    train_model(epochs=200) # 이 파일을 직접 실행하면 200 epoch 동안 모델 학습
    evaluate_model() # 학습이 끝나면 훈련셋, 테스트셋의 정확도를 출력


# 이렇게 저렇게 조절해봐도 훈련, 테스트 데이터셋 모두 약 75% 정확도입니다.