import os
import shutil
import warnings
import matplotlib.pyplot as plt
import numpy as np
import imghdr
import pandas as pd
import pickle # 파일 저장에 사용됨

#pip install tqdm
from tqdm import tqdm # 학습 진행 상황 시각화를 위해 추가

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torchvision import datasets, transforms
from PIL import Image
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
# 이후 PyTorch, NumPy, TensorFlow 등을 import 합니다.
# 경고 무시 설정
warnings.filterwarnings('ignore')

# 1. 경로 설정 및 하이퍼파라미터
original_dataset_dir = './data/cats_and_dogs/train'

"""
만들려고 하는 구조

cats_and_dogs
ㄴ train

여기서 아래와 같이

cats_and_dogs
ㄴ train
  ㄴ cats
  ㄴ dogs
ㄴ test
  ㄴ cats
  ㄴ dogs
ㄴ validation
  ㄴ cats
  ㄴ dogs
"""

base_dir = './data/cats_and_dogs_small'

train_dir = os.path.join(base_dir, 'train')
validation_dir = os.path.join(base_dir, 'validation')
test_dir = os.path.join(base_dir, 'test')
# os.path.join : 경로 정리해줌

model_save_path_pth = 'cats_and_dogs_model.pth'
history_filepath = 'cats_and_dogs_history.pkl'
# 학습해놓은 것 저장

epochs = 10
batch_size = 16
img_height = 180
img_width = 180
num_epochs = 30 # 예시로 epoch 수를 30으로 설정했습니다.
learning_rate = 0.001 # learning_rate 추가

# GPU 사용 가능 여부 확인
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"사용 중인 디바이스: {device}")

# 이미지 복사 함수 
def ImageCopyMove():
    # 경로 있는지 확인 : os.path.exists -> 경로 있으면 True, 경로 없으면 False
    if os.path.exists(base_dir):
        shutil.rmtree(base_dir, ignore_errors=True)
        # shutil : 아마도 shell util
        # rmtree : 밑에있는 tree(구조) 제거
    os.makedirs(train_dir) # 디렉토리 생성
    os.makedirs(validation_dir)
    os.makedirs(test_dir)
    
    train_cats_dir = os.path.join(train_dir, 'cats')
    train_dogs_dir = os.path.join(train_dir, 'dogs')
    validation_cats_dir = os.path.join(validation_dir, 'cats')
    validation_dogs_dir = os.path.join(validation_dir, 'dogs')
    test_cats_dir = os.path.join(test_dir, 'cats')
    test_dogs_dir = os.path.join(test_dir, 'dogs')

    os.makedirs(train_cats_dir)
    os.makedirs(train_dogs_dir)
    os.makedirs(validation_cats_dir)
    os.makedirs(validation_dogs_dir)
    os.makedirs(test_cats_dir)
    os.makedirs(test_dogs_dir)
    
    #파일 이름 규칙 ["cat.0.jpg", "cat.1.jpg",..... ]

    # train - cats 
    fnames = ['cat.{}.jpg'.format(i) for i in range(1000)]
    for fname in fnames:
        src = os.path.join(original_dataset_dir, fname) # 원래 있던 파일에서 그 이름
        dst = os.path.join(train_cats_dir, fname) # 새로 만들 파일에도 그 이름
        shutil.copyfile(src, dst) # 복사해서 해당 경로에 넣기 (원래꺼 복사->새거에 붙여넣기)?

    # val - cats 
    fnames = ['cat.{}.jpg'.format(i) for i in range(1000, 1500)]
    for fname in fnames:
        src = os.path.join(original_dataset_dir, fname) 
        dst = os.path.join(validation_cats_dir, fname) 
        shutil.copyfile(src, dst) 
    
    # test - cats
    fnames = ['cat.{}.jpg'.format(i) for i in range(1500, 2000)]
    for fname in fnames:
        src = os.path.join(original_dataset_dir, fname)
        dst = os.path.join(test_cats_dir, fname)
        shutil.copyfile(src, dst)
    
    # train - dogs
    fnames = ['dog.{}.jpg'.format(i) for i in range(1000)]
    for fname in fnames:
        src = os.path.join(original_dataset_dir, fname)
        dst = os.path.join(train_dogs_dir, fname)
        shutil.copyfile(src, dst)
    
    # val - dogs
    fnames = ['dog.{}.jpg'.format(i) for i in range(1000, 1500)]
    for fname in fnames:
        src = os.path.join(original_dataset_dir, fname)
        dst = os.path.join(validation_dogs_dir, fname)
        shutil.copyfile(src, dst)
    
    # test - dogs
    fnames = ['dog.{}.jpg'.format(i) for i in range(1500, 2000)]
    for fname in fnames:
        src = os.path.join(original_dataset_dir, fname)
        dst = os.path.join(test_dogs_dir, fname)
        shutil.copyfile(src, dst)

    print("이미지 복사 및 폴더 생성 완료!")

ImageCopyMove()  

#cnn분류하기

# ======================================================================
# 1. 데이터 로딩 및 전처리 (Keras 코드와 동일)
# ======================================================================

# 데이터 만드는 수
# 폴더에서 이미지파일 읽어서 -> numpy로 바꾸어 저장
# folder : cats, dogs
# label : cat 0, dog 1
# split : train, val, test

def makeData(folder, label, mode):
    path = os.path.join(base_dir, mode, folder)
    # ./data/cats_and_dog_small/train/cats 이런식으로
    
    data = []  # 이미지 읽어서 numpy로 바꾼 내용 저장
    labels = []  # 이미지에 부여될 라벨 0, 1

    # os.listdir(path) : os를 작동시켜서 파일 목록을 다 가져온다
    i=1 
    for filename in os.listdir(path):
        if i%100==0: # 100번에 1번씩 뭐하고 있는지 보려고 넣음
            print(mode, folder, '->', i, filename)
        i += 1

        try: 
            kind = imghdr.what(os.path.join(path, filename)) # imghdr : 파일 타입 알려줌
            # bmp: 비트맵(그림판에서 저장한 형식, 용량이 큼->웹에 부적절 -> 정적이미지로 압축한 게 jpg, 동영상은 mpeg
            
            if kind in ["gif", "png", "jpeg", "jpg"]:
                img = Image.open(os.path.join(path, filename)).convert('RGB')
                # PyTorch는 3채널 RGB를 선호
                resize_img = img.resize((img_height, img_width)) # 크기 줄이기, 맞춰주기
                pixel = np.array(resize_img) # 이미지 -> numpy 배열로 바꿈
                if pixel.shape==(img_height, img_width, 3): # 180*180*3일 경우만 실행
                    data.append(pixel)
                    labels.append(label)
        except Exception as e: # 오류 발생할 경우 예외처리
            print(f"{filename} error: {e}")
    # 리스트 타입에서 넘파이 배열로 변환
    data = np.array(data)
    labels = np.array(labels)

# numpy의 배열 저장은 savez 함수 사용, 확장자는 반드시 npz
# 저장할 때, key=value 형태로 저장
    np.savez(f'imagedata{label}_{mode}.npz', data=data, targets=labels)
    print("파일저장완료")


# 아래 코드는 이미 생성된 npz 파일이 있다고 가정하고 로딩하는 코드
# makeData 함수는 위 Keras 코드의 실행 결과와 동일한 데이터를 생성

def dataCreate():
    animals = ['cats', 'dogs']
    label=0 
    for animal in animals:
        print(animal + '작업중....')
        makeData(animal, label, 'train')
        makeData(animal, label, 'validation')
        makeData(animal, label, 'test')
        label += 1

dataCreate()
# 이 함수는 한 번만 호출(아까 한번 호출해서 돌려서, 파일 만들어졌음)


# npz로 export된 애들을 합침
# numpy 배열 내용 합칠 땐 concatenate 사용
def load_and_concat_data(mode):
    datas = []
    targets = []
    for label in range(2):
        npz_file = np.load(f"imagedata{label}_{mode}.npz")
        datas.append(npz_file["data"])
        targets.append(npz_file["targets"])
    
    # 마지막에 data 더한 거, targets 더한 거, 이렇게 동시에 2개를 리턴한다
    # 원래 함수 반환값은 반드시 한 개이지만, 파이썬은 tuple을 사용해서 여러 개를 감싸서 보낼 수 있다
    return np.concatenate(datas, axis=0), np.concatenate(targets, axis=0)



trainData_np, trainTarget_np = load_and_concat_data('train')
valData_np, valTarget_np = load_and_concat_data('validation')
testData_np, testTarget_np = load_and_concat_data('test')

# 데이터 형태 변환 (PyTorch에 맞게)
# PyTorch는 `channels_first` (C, H, W) 형태를 선호합니다.
# 데이터 정규화: 0-255 -> 0.0-1.0
# numpy -> torch.tensor -> dataset -> dataloader
# permute(0, 3, 1, 2) numpy -> pytorch tensor로 바꿀 때 사용하는 함수
# permute는 차원 순서 (기존순서 0, 1, 2, 3)를 바꿔줌
trainData_tensor = torch.from_numpy(trainData_np).float().permute(0, 3, 1, 2) / 255.0
valData_tensor = torch.from_numpy(valData_np).float().permute(0, 3, 1, 2) / 255.0
testData_tensor = torch.from_numpy(testData_np).float().permute(0, 3, 1, 2) / 255.0

# PyTorch에서는 One-Hot Encoding을 사용하지 않고, CrossEntropyLoss에 정수 라벨을 바로 전달
# 이진분유지만 라벨링 된 것 같아서 걍 CrossEntropyLoss 사용, y타입은 long으로
trainTarget_tensor = torch.from_numpy(trainTarget_np).long()
valTarget_tensor = torch.from_numpy(valTarget_np).long()
testTarget_tensor = torch.from_numpy(testTarget_np).long()

print(f"Train Data Shape: {trainData_tensor.shape}")
print(f"Train Data Shape: {valData_tensor.shape}")
print(f"Test Data Shape: {testData_tensor.shape}")

# 데이터 로더 생성
train_dataset = TensorDataset(trainData_tensor, trainTarget_tensor)
val_dataset = TensorDataset(valData_tensor, valTarget_tensor)
test_dataset = TensorDataset(testData_tensor, testTarget_tensor)

train_loader = DataLoader(dataset=train_dataset, batch_size=100, shuffle=True)
val_loader = DataLoader(dataset=val_dataset, batch_size=100, shuffle=False)
test_loader = DataLoader(dataset=test_dataset, batch_size=100, shuffle=False)

# ======================================================================
# 2. 모델 정의 (Fully-Connected Network)
# ======================================================================

# Keras의 Sequential 모델과 동일한 구조의 PyTorch 모델 정의
# 입력 형태 (150*150*3) -> Dense(256) -> Dense(64) -> Dense(32) -> Dense(5)
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()

        # 입력 : (n, 3, 180, 180)
        # 1단계 합성곱
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1, stride=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        # 180/2 => 90*90

        # 2단계 합성곱
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1, stride=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        # 90/2 => 75*75
        # 64*45*45

        self.fc_input_size = 64 * 45 * 45

        self.fc1 = nn.Linear(self.fc_input_size, 256) #앞은 이미지 고정값, 256은 출력값(수정가능)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, 2) # 클래스 2개
    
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
        x = self.fc4(x) # 이진분류지만 CrossEntropyLoss사용(라벨링되어있어서), 출력 logits, softmax 자동처리
        return x

# 모델 인스턴스 생성
model = SimpleNN()
print(model)

# ======================================================================
# 3. 모델 컴파일 및 학습
# ======================================================================

# 손실 함수와 옵티마이저 정의
criterion = nn.CrossEntropyLoss() # Keras의 'categorical_crossentropy'와 동일
optimizer = optim.Adam(model.parameters(), lr=learning_rate) # learning rate는 기본값으로 설정
# optimizer : SGD, Adam, RMSProp 모두 경사하강법


# train, test 데이터 사용해서 학습 및 평가하기
def train_model():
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

train_model()


# train, test 데이터만으로 학습 및 평가했을 때
# 훈련셋 정확도: 90.30%
# 테스트셋 정확도: 65.70%


# ======================================================================
# 4. 모델 평가
# ======================================================================

# 강사님이랑 validation 데이터로 평가예정

# def test_model():
#     model.eval()
#     val_correct = 0
#     val_total = 0
#     with torch.no_grad():
#         for inputs, labels in test_loader:
#             inputs = inputs.to(device)
#             labels = labels.to(device)
#             outputs = model(inputs)
#             _, predicted = torch.max(outputs, 1)
#             total += labels.size(0)
#             correct += (predicted == labels).sum().item()

#     val_acc = 100 * val_correct / val_total
#     print(f'\n검증셋 정확도: {val_acc:.2f}%')
