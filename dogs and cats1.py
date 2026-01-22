import os
import shutil
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pickle
import imghdr
from PIL import Image as pilimg
from tqdm import tqdm 
from torch.utils.data import TensorDataset, DataLoader
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from PIL import Image

# OMP Error 방지 설정
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
warnings.filterwarnings('ignore')

# 1. 경로 설정 및 파라미터
original_dataset_dir = './data/cats_and_dogs/train'
base_dir = './data/cats_and_dogs_small'

train_dir = os.path.join(base_dir, 'train')
validation_dir = os.path.join(base_dir, 'validation')
test_dir = os.path.join(base_dir, 'test')

model_save_path_pth = 'cats_and_dogs_model.pth'
history_filepath = 'cats_and_dogs_history.pkl'

batch_size = 100
# NOTE: makeData 함수 내에서 150x150으로 리사이즈하므로, 이 크기를 150으로 통일합니다.
img_height = 150 
img_width = 150
num_epochs = 3
learning_rate = 0.001 

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"사용 중인 디바이스: {device}")

# 이미지 복사 함수 (수정 없음)
#이미지 한 폴더 몰려있으니까 내가 원하는 형태로 가공하는 작업 
#스크립트 - 별도의 번역기가 없는 언어를 말함  
def ImageCopyMove():
    if os.path.exists(base_dir):
        shutil.rmtree(base_dir, ignore_errors=True)
    # ... (폴더 생성 및 파일 복사 로직 생략) ...
    # 원본 코드와 동일하게 실행됩니다.
    
    # --- 폴더 생성 ---
    os.makedirs(train_dir, exist_ok=True) 
    os.makedirs(validation_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    train_cats_dir, train_dogs_dir = os.path.join(train_dir, 'cats'), os.path.join(train_dir, 'dogs')
    validation_cats_dir, validation_dogs_dir = os.path.join(validation_dir, 'cats'), os.path.join(validation_dir, 'dogs')
    test_cats_dir, test_dogs_dir = os.path.join(test_dir, 'cats'), os.path.join(test_dir, 'dogs')
    os.makedirs(train_cats_dir, exist_ok=True)
    os.makedirs(train_dogs_dir, exist_ok=True)
    os.makedirs(validation_cats_dir, exist_ok=True)
    os.makedirs(validation_dogs_dir, exist_ok=True)
    os.makedirs(test_cats_dir, exist_ok=True)
    os.makedirs(test_dogs_dir, exist_ok=True)
    
    # --- 파일 복사 (훈련, 검증, 테스트) ---
    def copy_files(source_range, dest_dir, prefix):
        for i in source_range:
            fname = f'{prefix}.{i}.jpg'
            src = os.path.join(original_dataset_dir, fname)
            dst = os.path.join(dest_dir, fname)
            if os.path.exists(src):
                shutil.copyfile(src, dst)
            else:
                # 데이터셋이 없는 경우 경고를 띄울 수 있습니다.
                pass 

    # Cats
    copy_files(range(1000), train_cats_dir, 'cat')
    copy_files(range(1000, 1500), validation_cats_dir, 'cat')
    copy_files(range(1500, 2000), test_cats_dir, 'cat')
    # Dogs
    copy_files(range(1000), train_dogs_dir, 'dog')
    copy_files(range(1000, 1500), validation_dogs_dir, 'dog')
    copy_files(range(1500, 2000), test_dogs_dir, 'dog')

    print("이미지 복사 및 폴더 생성 완료!")


# ======================================================================
# 1. 데이터 로딩 및 전처리
# ======================================================================

# makeData 함수: 데이터 경로 및 크기 변수 통일
def makeData(folder, label, isTrain):
    # 경로를 'cats_and_dogs_small'로 수정
    if isTrain == 'train':
        path = os.path.join(base_dir, 'train', folder)
    else:
        path = os.path.join(base_dir, 'test', folder)
    
    data = []
    labels = []
    
    print(f"Loading data from: {path}")

    i=1 
    for filename in os.listdir(path):
        if i % 500 == 0: 
            print(f"Processed {i} files in {folder}")
        i += 1
        try: 
            # imghdr 대신 filetype 사용을 권장하지만, 기존 코드를 최대한 유지
            # kind = imghdr.what(os.path.join(path, filename)) 
            # if kind in ["gif", "png", "jpeg", "jpg"]: 
            
            # imghdr 오류를 피하기 위해 파일 확장자로 대체 확인
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.gif')):
                img = pilimg.open(os.path.join(path, filename)).convert('RGB')
                # 크기를 img_height/img_width (150x150)로 통일
                resize_img = img.resize((img_width, img_height))
                pixel = np.array(resize_img)
                if pixel.shape==(img_height, img_width, 3): 
                    data.append(pixel)
                    labels.append(label)
        except Exception as e:
            # print(f"{filename} error: {e}") # 데이터 로드 시 오류 메시지가 너무 많아 주석 처리
            pass

    np.savez(f"image{str(label)}_{isTrain}.npz", data=data, targets=labels)
    print(f"파일 저장 완료: image{str(label)}_{isTrain}.npz (Count: {len(data)})")


def dataCreate():
    flowers = ["cats", "dogs"]
    label=0 
    for flower in flowers:
        print(flower + " 작업중 ....")
        makeData(flower, label, 'train')
        makeData(flower, label, 'test')
        label += 1

def load_and_concat_data(mode):
    datas = []
    targets = []
    # 고양이(0), 개(1) 2개 레이블만 로드
    for label in range(2): 
        try:
            npz_file = np.load(f"image{label}_{mode}.npz")
            datas.append(npz_file["data"])
            targets.append(npz_file["targets"])
        except FileNotFoundError:
            print(f"Error: image{label}_{mode}.npz 파일을 찾을 수 없습니다. dataCreate()를 먼저 실행해 주세요.")
            return np.array([]), np.array([])
    
    # 빈 배열 처리
    if not datas:
        return np.array([]), np.array([])

    return np.concatenate(datas, axis=0), np.concatenate(targets, axis=0)

dataCreate() # 필요 시 주석 해제하여 데이터 파일 생성

trainData_np, trainTarget_np = load_and_concat_data('train')
testData_np, testTarget_np = load_and_concat_data('test')

# 데이터 형태 변환 (PyTorch에 맞게)
trainData_tensor = torch.from_numpy(trainData_np).float().permute(0, 3, 1, 2) / 255.0
testData_tensor = torch.from_numpy(testData_np).float().permute(0, 3, 1, 2) / 255.0
trainTarget_tensor = torch.from_numpy(trainTarget_np).long()
testTarget_tensor = torch.from_numpy(testTarget_np).long()

print(f"Train Data Shape: {trainData_tensor.shape}")
print(f"Test Data Shape: {testData_tensor.shape}")

# 데이터 로더 생성
train_dataset = TensorDataset(trainData_tensor, trainTarget_tensor)
test_dataset = TensorDataset(testData_tensor, testTarget_tensor)

train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

# ======================================================================
# 2. 모델 정의 (SimpleCNN - CNN으로 수정됨) 🌟
# ======================================================================

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        
        # 이미지 크기: 150x150
        
        # N : 데이터 개수
        # 32 : 필터 개수를 32개 만드셈
        # 1단계: (N, 3, 150, 150) -> (N, 32, 75, 75)
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2) # 중요요소만 택, 이미지 크기 줄임
        
        # 2단계: (N, 32, 75, 75) -> (N, 64, 37, 37) (75/2 = 37.5 -> 37)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # 2로 나눴을 때 나머지 숫자는 버림 
        # 최종 특징 맵 크기: 64 채널 * 37 * 37
        self.fc_input_size = 64 * 37 * 37 
        
        # 완전 연결 레이어 (분류기)
        self.fc1 = nn.Linear(self.fc_input_size, 256) # 필수
        self.relu = nn.ReLU() 
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, 32)
        # 출력: 2개의 클래스 (고양이/개)
        self.fc4 = nn.Linear(32, 2) # 필수
        
    def forward(self, x):
        x = self.relu(self.conv1(x)) 
        # convolution에서는 4차원을 그대로 입력 받음 (cnn은 공간정보 손실 방지)
        # 차원변환 불요
        x = self.pool1(x) # maxpooling 중요한 것만 남긴다
        x = self.relu(self.conv2(x))
        x = self.pool2(x)
        
        # 평탄화 (Flatten)
        # cnn이 준 정보는 4차원 -> dnn에 적합한 2차원으로 펼침
        # dnn : 완전연결신경팡 = 본래 신경망 = feed forward
        x = x.view(-1, self.fc_input_size)

        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.fc4(x)
        return x

# 모델 인스턴스 생성 및 device 이동
model = SimpleCNN().to(device)
print(model)
# 모델 출력하면 내부구조 확인 가능

# ======================================================================
# 3. 모델 컴파일 및 학습
# ======================================================================

# 손실 함수와 옵티마이저 정의
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate) # learning_rate 사용

epochs = num_epochs # 30 에포크 사용

# 학습 루프
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    
    # 훈련 단계
    # tqdm 학습단계를 예쁘게 보여주는 util 
    train_loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs} [Train]")
    for i, (inputs, labels) in enumerate(train_loop):
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        # tqdm 진행속도가 출력됨
        train_loop.set_postfix(batch_loss=loss.item())

    # 정확도/손실 계산 (매 에포크 종료 시)
    model.eval()
    val_correct = 0
    val_total = 0
    running_val_loss = 0.0
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_val_loss += loss.item()
            
            _, predicted = torch.max(outputs.data, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    avg_train_loss = running_loss / len(train_loader)
    avg_val_loss = running_val_loss / len(test_loader)
    val_acc = 100 * val_correct / val_total
    
    print(f'\n[Epoch {epoch + 1}/{epochs}]')
    print(f'  Training Loss: {avg_train_loss:.4f}')
    print(f'  Validation Loss: {avg_val_loss:.4f}, Validation Accuracy: {val_acc:.2f}%')


# # ======================================================================
# # 4. 모델 평가
# # ======================================================================

model.eval()
train_correct = 0
train_total = 0
test_correct = 0
test_total = 0

# 훈련셋 평가
with torch.no_grad():
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)
        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()

# 테스트셋 평가
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)
        test_total += labels.size(0)
        test_correct += (predicted == labels).sum().item()

train_acc = 100 * train_correct / train_total
test_acc = 100 * test_correct / test_total

print(f'\n--- 최종 평가 결과 ---')
print(f'훈련셋 정확도: {train_acc:.2f}%')
print(f'테스트셋 정확도: {test_acc:.2f}%')
   