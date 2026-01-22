import torch  # PyTorch의 메인 라이브러리
import torch.nn as nn  # PyTorch의 신경망(Network)을 만드는 모듈
import torch.optim as optim  # PyTorch의 최적화(Optimizer) 모듈
from torch.utils.data import TensorDataset, DataLoader  # PyTorch의 데이터 로딩 유틸리티
# TensorDataset: 입력X, 라벨y를 한 쌍(dataset)으로 묶어주는 클래스
# DataLoader: batch단위로 데이터 불러오기
import seaborn as sns # seaborn에서 penguins 데이터 불러오 ㄹ예정
from sklearn.model_selection import train_test_split # 사이킷런의 데이터분할 함수
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
# Scaling(정규화) 도구
import numpy as np # 파이썬에서 수학 및 array 연산을 위한 라이브러리
import pandas as pd

# 1. 데이터 준비
# seaborn에서 penguins 데이터 불러오기
penguins = sns.load_dataset('penguins')
penguins = penguins.dropna()

# feature(island, sex) 원핫인코딩, target 레이블인코딩
cols = ['island', 'sex']
onehot = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
encoded = onehot.fit_transform(penguins[cols])
encoded_df = pd.DataFrame(encoded, columns=onehot.get_feature_names_out(cols), index = penguins.index)
le = LabelEncoder()
penguins['species'] = le.fit_transform(penguins['species'])
penguins = pd.concat([penguins.drop(columns=cols), encoded_df], axis=1)

X = penguins.drop(['species'], axis=1).to_numpy()
y = penguins['species'].to_numpy()


# 데이터 표준화 (Normalization)-> 딥러닝, SVM에서 필요 (다른 알고리즘에선 불필요)
# 신경망 학습 성능 향상을 위해 각 특성의 평균을 0, 분산을 1로 만듭니다.
scaler = StandardScaler() # 데이터 scale을 바꿔주는 scaling 도구, scaler 변수로 지정
X = scaler.fit_transform(X) # X값을 scaling하여 변환된 X값으로 다시 저장

# 학습(train) 데이터와 테스트(test) 데이터로 분리
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
# stratify : 데이터 불균형할 때 (ex.암환자분류) 불균형한 비율을 그대로 유지하면서 split. =y : y비율에 맞춰라


# torch.tensor() : NumPy 배열을 PyTorch 텐서로 변환, 딥러닝 프레임워크가 이해할 수 있는 자료형
# 딥러닝에서는 float32가 표준
# PyTorch의 Cross Entropy Loss(손실함수)는 y(정답)가 정수형(Long Tensor)이어야 함
# y 정수형-> 레이블 인코딩으로 정수 class index 형태로. 즉, Long 타입: 정수 클래스번호 자료형
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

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

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

# 2. 모델 정의 (다층 퍼셉트론, MLP)
# penguins 데이터는 9개의 특성(feature)을 가지므로 입력 레이어는 9개 노드,
# 3개 클래스로 분류하므로 출력 레이어는 3개 노드를 가집니다.
#PenguinsClassifier는 nn.Module을 상속받아 신경망 모델을 정의합니다

# 첫번째 레이어 입력 개수 : 9
# 마지막 레이어 출력 개수 : 3종류 3개
# 신경망 설계 : 클래스 생성하여 사용.
# 파이토치가 만든 nn.Module 클래스를 상속받아서 만든다.

class PenguinsClassifier(nn.Module): # PyTorch의 신경망모델은 nn.Module 상속하여 만듦
    def __init__(self): # 모델의 레이어들 정의 (신경망의 구성요소 선언)
        super(PenguinsClassifier, self).__init__() #부모 생성자 호출하기(nn.Module 초기화 메서드 호출)
        self.fc1 = nn.Linear(9, 16)  # 입력(9) -> 은닉층(16), 은닉층 수는 내맘대루(이만큼 학습함)
        self.relu = nn.ReLU() #활성화 함수 #비선형성 부여하여 딥러닝이 단순선형모델이 아니게 함
        self.fc2 = nn.Linear(16, 16) # 은닉층(16) -> 은닉층(16) # 은닉층 하나 더 만들기
        self.fc2_1 = nn.Linear(16, 32) # 은닉층(16) -> 은닉층(32) # 은닉층 하나 더 만들기
        self.fc3 = nn.Linear(32, 3)  # 은닉층(32) -> 출력(3)

# 부모한테 있는 함수를 재정의 - 학습루틴 / 히든레이어 넣뺏 통해서 제어
    def forward(self, x): # 신경망의 순전파(Forward Propagation) 과정 정의
        x = self.fc1(x) # 입력레이어
        x = self.relu(x) # 활성화함수
        x = self.fc2(x) # 히든레이어
        x = self.relu(x) # 활성화함수
        x = self.fc2_1(x) # 히든레이어
        x = self.relu(x) # 활성화함수
        x = self.fc3(x)  #소프트맥스함수 필요 없음 (토치에선 Cross Entropy Loss가 알아서 softmax 계산, 케라스는 따로 해야댐)
        return x

# 모델, 손실 함수, 옵티마이저 초기화
model = PenguinsClassifier() # 방금 정의한 신경망 모델 IrsiClassifier의 인스턴스 생성
criterion = nn.CrossEntropyLoss() # 다중분류의 손실함수, softmax가 호출된다
"""
nn.CrossEntropyLoss는 다음과 같은 기능을 하나로 묶어 제공합니다.

소프트맥스(Softmax): 모델의 최종 출력값(로짓, logit)을 
각 클래스에 대한 확률 분포로 변환합니다.
로그(Log): 확률값에 로그를 취합니다.(작은 확률은 큰 음수로 변함)
음의 로그 가능도(Negative Log Likelihood) 손실 계산: 정답 클래스에 대한 확률의 로그값에 음수를 취해 손실을 계산합니다.
ex. 정답이 클래스 0이고, softmax(클래스 0일 확률)가 0.61이면 Loss = -log(0.61): 확률이 높을수록 손실은 줄어듦
"""
optimizer = optim.Adam(model.parameters(), lr=0.01)
# Adam 옵티마이저: 딥러닝에서 가장 널리 사용되는 파라미터 업데이트 알고리즘, 경사하강법 사용
# model.parameters(): PenguinsClassifier() 내부에 있는 학습가능한 파라미터(가중치, 편향)를 opimozer에게 넘겨줌
# lr=0.01: learning rate(학습률), 한번의 업데이트에서 얼마나 크게 가중치를 바꿀지 결정

# 3. 모델 학습 (파이토치는 아래처럼 노가다, 케라스는 아래 과정을 fit으로 한번에 할 수 있음)
def train_model(epochs): # 학습을 수행하는 함수 정의, epochs: 몇 번 동안 모델학습할 건지
    for epoch in range(epochs): # 전체 데이터를 epochs번 학습
        for inputs, labels in train_loader: # train loader가 데이터셋을 batch 단위로 잘라서 제공
            # inputs: X batch(배치크기, feature수), labels: y batch(배치크기,)
            optimizer.zero_grad()  # 그라디언트 초기화
            # backward()하면 gradient가 더해지기 때문에 매 batch마다 gradient를 0으로 리셋
            outputs = model(inputs) # 순전파, forward 함수 호출
            # 모델에 input(batch)를 넣어서 예측값(logits)을 계산, 마지막 layer 출력(logits)을 outputs에 저장
            loss = criterion(outputs, labels) # 손실 계산
            # criterion: nn.CrossEntropyLoss() # 손실 값을 반환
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
            outputs = model(inputs) # batch 단위로 모델에 넣어서 forward 수행
            _, predicted = torch.max(outputs.data, 1) # 예측값 추출
            # outputs: logits 리스트 -> 그중 가장 큰 값의 인덱스가 예측 클래스
            # torch.max(outputs, 1) -> (value, indices) 반환
            # 여기서 인덱스(클래스 번호)만 필요하니까 _, predicted로 변수 할당하여 value는 버리고 indices만 받음
            total_train += labels.size(0) # batch 크기
            correct_train += (predicted == labels).sum().item() # 맞춘 개수만 더하기
        
        accuracy_train = 100 * correct_train / total_train # 맞춘 개수 / 샘플(batch) 개수 = 정확도
        print(f'훈련 데이터셋 정확도: {accuracy_train:.2f}%')
        
        # 테스트 데이터셋 정확도 계산
        correct_test = 0
        total_test = 0
        for inputs, labels in test_loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total_test += labels.size(0)
            correct_test += (predicted == labels).sum().item()
        
        accuracy_test = 100 * correct_test / total_test
        print(f'테스트 데이터셋 정확도: {accuracy_test:.2f}%')

# 학습 및 평가 실행
if __name__ == '__main__':
    # 파일을 python 파일이름.py 이렇게 실행하면 파이썬은 자동으로 이 파일의 __name__을 '__main__'으로 설정
    # 모듈 import가 아닌, 직접 이 파일을 실행했을 때만 학습/평가할 수 있도록 메인 진입점 지정
    train_model(epochs=10) # 이 파일을 직접 실행하면 100 epoch 동안 모델 학습
    evaluate_model() # 학습이 끝나면 훈련셋, 테스트셋의 정확도를 출력


    # 100% 나오긴 하는데...맞나여?