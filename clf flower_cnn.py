import numpy as np
import os
import random
from PIL import Image as pilimg
import imghdr
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader



# ======================================================================
# 1. 데이터 로딩 및 전처리 (Keras 코드와 동일)
# ======================================================================

# 데이터 만드는 수
# 폴더에서 이미지파일 읽어서 -> numpy로 바꾸어 저장
# folder : 내가 저장할 공간
# label : daisy 0, dandelion 1, sunflower 2, isTrain - train 훈련 셋 
def makeData(folder, label, isTrain):
    if isTrain == 'train':
        path = "./data/flowers_/train/" + folder
    else:
        path = "./data/flowers_/test/" + folder
    data = []  # 이미지 읽어서 numpy로 바꾼 내용 저장
    labels = []  # 이미지에 부여될 라벨 0, 1, 2

    # os.listdir(path) : os를 작동시켜서 파일 목록을 다 가져온다
    i=1 
    for filename in os.listdir(path):
        if i%100==0: # 100번에 1번씩 뭐하고 있는지 보려고 넣음
            print(i, filename)
        i += 1
        try: 
            kind = imghdr.what(path + "/" + filename) # imghdr : 파일 타입 알려줌
            # bmp: 비트맵(그림판에서 저장한 형식, 용량이 큼->웹에 부적절 -> 정적이미지로 압축한 게 jpg, 동영상은 mpeg
            if kind in ["gif", "png", "jpeg", "jpg"]:
                img = pilimg.open(path + "/" + filename).convert('RGB') # PyTorch는 3채널 RGB를 선호
                resize_img = img.resize((150, 150)) # 크기 줄이기, 맞춰주기
                pixel = np.array(resize_img) # 이미지 -> numpy 배열로 바꿈
                if pixel.shape==(150, 150, 3): # 이미지가 150*150*3일 경우만
                    data.append(pixel)
                    labels.append(label)
        except Exception as e: # 오류 발생할 경우 예외처리
            print(f"{filename} error: {e}")

# numpy의 배열 저장은 savez 함수 사용, 확장자는 반드시 npz
# 저장할 때, key=value 형태로 저장
    np.savez("imagedata{}.npz".format(str(label) + '_' + isTrain), data=data, targets=labels)
    print("파일저장완료")

# makeData('daisy', 0, 'train')
# makeData('dandelion', 1, 'train')
# makeData('rose', 2, 'train')
# makeData('sunflower', 3, 'train')
# makeData('tulip', 4, 'train')

# makeData('daisy', 0, 'test')
# makeData('dandelion', 1, 'test')
# makeData('rose', 2, 'test')
# makeData('sunflower', 3, 'test')
# makeData('tulip', 4, 'test')

# 이미 생성된 npz 파일이 있다고 가정하고 로딩하는 코드
# makeData 함수는 위 Keras 코드의 실행 결과와 동일한 데이터를 생성

def dataCreate():
    flowers = ["daisy", "dandelion", "rose", "sunflower", "tulip"]
    label=0 
    for flower in flowers:
        print(flower + '작업중....')
        makeData(flower, label, 'train')
        makeData(flower, label, 'test')
        label += 1


# npz로 export된 애들을 합침
# numpy 배열 내용 합칠 땐 concatenate 사용
def load_and_concat_data(mode):
    datas = []
    targets = []
    for label in range(5):
        npz_file = np.load(f"imagedata{label}_{mode}.npz")
        datas.append(npz_file["data"])
        targets.append(npz_file["targets"])
    
    # 마지막에 data 더한 거, targets 더한 거, 이렇게 동시에 2개를 리턴한다
    # 원래 함수 반환값은 반드시 한 개이지만, 파이썬은 tuple을 사용해서 여러 개를 감싸서 보낼 수 있다
    return np.concatenate(datas, axis=0), np.concatenate(targets, axis=0)

dataCreate()
# 이 함수는 한 번만 호출(아까 한번 호출해서 돌려서, 파일 만들어졌음)

trainData_np, trainTarget_np = load_and_concat_data('train')
testData_np, testTarget_np = load_and_concat_data('test')

# 데이터 형태 변환 (PyTorch에 맞게)
# PyTorch는 `channels_first` (C, H, W) 형태를 선호합니다.
# 데이터 정규화: 0-255 -> 0.0-1.0
# numpy -> torch.tensor -> dataset -> dataloader
# permute(0, 3, 1, 2) numpy -> pytorch tensor로 바꿀 때 사용하는 함수
# permute는 차원 순서 (기존순서 0, 1, 2, 3)를 바꿔줌
trainData_tensor = torch.from_numpy(trainData_np).float().permute(0, 3, 1, 2) / 255.0
testData_tensor = torch.from_numpy(testData_np).float().permute(0, 3, 1, 2) / 255.0

# PyTorch에서는 One-Hot Encoding을 사용하지 않고, CrossEntropyLoss에 정수 라벨을 바로 전달
trainTarget_tensor = torch.from_numpy(trainTarget_np).long()
testTarget_tensor = torch.from_numpy(testTarget_np).long()

print(f"Train Data Shape: {trainData_tensor.shape}")
print(f"Test Data Shape: {testData_tensor.shape}")

# 데이터 로더 생성
train_dataset = TensorDataset(trainData_tensor, trainTarget_tensor)
test_dataset = TensorDataset(testData_tensor, testTarget_tensor)

train_loader = DataLoader(dataset=train_dataset, batch_size=100, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=100, shuffle=False)

# ======================================================================
# 2. 모델 정의 (Fully-Connected Network)
# ======================================================================

# Keras의 Sequential 모델과 동일한 구조의 PyTorch 모델 정의
# 입력 형태 (150*150*3) -> Dense(256) -> Dense(64) -> Dense(32) -> Dense(5)
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()

        # (n, 3, 150, 150)
        # 1단계 합성곱
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1, stride=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        # 150/2 => 75*75

        # 2단계 합성곱
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1, stride=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        # 75/2 => 37.5 =>자름 =>  37 => 37*37
        # 64*37*37

        self.fc_input_size = 64 * 37 * 37

        self.fc1 = nn.Linear(self.fc_input_size, 256) #앞은 이미지 고정값, 256은 출력값(수정가능)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, 5) # 5개의 클래스 (daisy, dandelion, ...)
    
    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool1(x)
        x = self.relu(self.conv2(x))
        x = self.pool2(x)
        #중간 평탄화 작업
        x = x.view(-1, self.fc_input_size)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.fc4(x)
        return x

# 모델 인스턴스 생성
model = SimpleNN()
print(model)

# ======================================================================
# 3. 모델 컴파일 및 학습
# ======================================================================

# 손실 함수와 옵티마이저 정의
criterion = nn.CrossEntropyLoss() # Keras의 'categorical_crossentropy'와 동일
optimizer = optim.SGD(model.parameters(), lr=0.01) # learning rate는 기본값으로 설정
# optimizer : SGD, Adam, RMSProp 모두 경사하강법

epochs = 30

# 학습 루프
for epoch in range(epochs):
    model.train() # 모델을 학습 모드로 설정
    running_loss = 0.0
    for i, (inputs, labels) in enumerate(train_loader):
        # 그래디언트 초기화
        optimizer.zero_grad()
        # 순전파 (forward pass)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        # 역전파 (backward pass) 및 옵티마이저 스텝
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f'Epoch {epoch + 1}/{epochs}, Loss: {running_loss / len(train_loader):.4f}')

# ======================================================================
# 4. 모델 평가
# ======================================================================

# 모델을 평가 모드로 설정
model.eval()
train_correct = 0
train_total = 0
test_correct = 0
test_total = 0

# 훈련셋 평가
with torch.no_grad(): # 평가 시에는 그래디언트를 계산하지 않음
    for inputs, labels in train_loader:
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)
        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()

# 테스트셋 평가
with torch.no_grad():
    for inputs, labels in test_loader:
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)
        test_total += labels.size(0)
        test_correct += (predicted == labels).sum().item()

train_acc = 100 * train_correct / train_total
test_acc = 100 * test_correct / test_total

print(f'\n훈련셋 정확도: {train_acc:.2f}%')
print(f'테스트셋 정확도: {test_acc:.2f}%')