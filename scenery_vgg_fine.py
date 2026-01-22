# 사전학습된 vgg16을 사용하여 특성을 추출한후 분류기를 연결하여 학습하기.
# 파인튜닝도 추가로 진행해주세요.

import cv2
import os
import shutil
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pickle  #파일저장에
from PIL import Image as pilimg
from tqdm import tqdm # 학습 진행 상황 시각화를 위해 추가

import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models # VGG16 모델을 위해 models 추가
from PIL import Image
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
# 이후 PyTorch, NumPy, TensorFlow 등을 import 합니다.
# 경고 무시 설정
warnings.filterwarnings('ignore')

import random

def set_seed(seed_value=42):
    random.seed(seed_value) # Python 기본 난수
    np.random.seed(seed_value) # NumPy 난수
    torch.manual_seed(seed_value) # PyTorch CPU 난수
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value) # PyTorch GPU 난수
        torch.cuda.manual_seed_all(seed_value) # PyTorch 모든 GPU 난수
        
        # CUDNN이 결정적 연산을 사용하도록 강제
        torch.backends.cudnn.deterministic = True 
        torch.backends.cudnn.benchmark = False
        

# 1. 경로 설정 및 파라미터

base_dir = './dataset'  

train_dir = os.path.join(base_dir, 'seg_train')
validation_dir = os.path.join(base_dir, 'seg_test')
test_dir = os.path.join(base_dir, '--') # 예측 있는 val과 test 있을 때 사용하기

model_save_path_pth = 'scenery_vgg16_model.pth' # vgg16 버전으로 파일명 변경
history_filepath = 'scenery_vgg16_history.pkl'
# 케라스 학습 도중의 각 에포크마다의 정확도, 손실값들을 저장하기 위한 파일명

batch_size = 16
img_height = 180 # vgg에 맞춤
img_width = 180 # vgg에 맞품
num_epochs = 3 # 예시로 epoch 수를 30으로 설정했습니다.
learning_rate = 0.001 # learning_rate 추가 # vgg에선 딱히 쓸 이유가 없구, 파인튜닝용 러닝레이트만쓰자
NUM_CLASSES = 6 # 클래스 수 6개


# GPU 사용 가능 여부 확인
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"사용 중인 디바이스: {device}")


# 2. PyTorch 모델 정의 (VGG16 기반 전이 학습)
class VGG16Transfer(nn.Module):
    def __init__(self, num_classes):
        super(VGG16Transfer, self).__init__()
        
        # 사전 훈련된 VGG16 모델 로드
        vgg16 = models.vgg16(weights=models.VGG16_Weights.DEFAULT) 
        # 이부분은 vgg16버전에 따라 다를 수 있으니 사용시 확인요
        
        # 1. 컨볼루션 기반 (특징 추출기) -> 특징추출기만 추출한다 (convolutional 파트만)
        self.features = vgg16.features
        
        # 2. VGG16 가중치 고정 (전이 학습의 특징 추출 방식) 완전중요!!
        for param in self.features.parameters():
            param.requires_grad = False
            
        # 3. 새로운 분류기 층 정의 (VGG16의 마지막 conv 층 출력 크기는 7x7x512)
        # 180x180 입력 시 VGG16 특징 출력 크기: 5x5x512
        # (180 / 2^5 = 5.625, max pooling 3번 후 180 -> 22.5 -> 11.25 -> 5.625, 정수화하면 5x5)
        # 완전연결신경망
        self.classifier = nn.Sequential(
            nn.Flatten(), # 평탄화
            nn.Linear(512 * 5 * 5, 512), # VGG16 출력 크기에 맞춰 변경 (5x5)
            nn.ReLU(),
            nn.Dropout(0.5), 
            nn.Linear(512, num_classes) # 출력 크기를 5개의 클래스로 변경 (Sigmoid 대신 Softmax 출력)
        )
        
    def forward(self, x):
        x = self.features(x) # VGG16 컨볼루션 기반 통과
        x = self.classifier(x) # 새로운 분류기 통과
        return x

# 3. 데이터 로딩 및 학습 함수
def DataIncrease():
    # 데이터 증강 및 전처리 파이프라인
    train_transforms = transforms.Compose([
        transforms.Resize((img_height, img_width)), 
        transforms.RandomHorizontalFlip(p=0.5), 
        transforms.RandomRotation(10), 
        transforms.ToTensor(), 
        # ImageNet 훈련된 모델 사용 시 필수적인 정규화
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((img_height, img_width)),
        transforms.ToTensor(),
        # ImageNet 정규화
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 데이터셋 불러오기
    train_dataset = datasets.ImageFolder(train_dir, transform=train_transforms)
    val_dataset = datasets.ImageFolder(validation_dir, transform=val_transforms)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # 클래스 이름 확인 (Predict 함수에서 사용하기 위해)
    class_names = train_dataset.classes
    print(f"클래스 이름: {class_names}")
    
    # VGG16 기반 모델 초기화
    model = VGG16Transfer(num_classes=NUM_CLASSES).to(device)
    # 초기에는 모든 파라미터가 고정되어 있습니다.
    # DataIncrease 함수 내에서 모델 초기화 후:


    # 마지막 컨볼루션 블록의 파라미터만 고정 해제 (예: model.features[24:]부터)
    # VGG16의 features는 총 31개의 레이어로 이루어져 있습니다.
    for i, layer in enumerate(model.features):
        if i > 20: # 예를 들어, 20번째 인덱스 이후의 레이어부터
            for param in layer.parameters():
                param.requires_grad = True

    # Fine-tuning을 위해 학습률을 매우 낮춥니다.(우리 데이터를 넣고 다시 학습하기 때문에 학습률을 아주 작게)
    fine_tuning_lr = 0.00001
    optimizer = optim.Adam(model.parameters(), lr=fine_tuning_lr)
    # 손실 함수: 다중 클래스 분류이므로 nn.CrossEntropyLoss 사용
    # 이 손실 함수는 내부적으로 Softmax와 NLLLoss를 포함합니다.
    criterion = nn.CrossEntropyLoss() 

    history = {'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': []}

    print("PyTorch VGG16 모델 학습 시작...")
    for epoch in range(num_epochs):
        # 훈련 단계 (Training Step)
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        train_loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        for images, labels in train_loop:
            images, labels = images.to(device), labels.to(device)
            # CrossEntropyLoss는 정수형 라벨(long)을 기대합니다. unsqueeze(1) 제거.
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels) # CrossEntropyLoss 사용
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            # 정확도 계산: outputs (N, C) -> torch.max(outputs, 1)로 예측 클래스 인덱스 얻기
            _, predicted = torch.max(outputs, 1) 
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
            
            train_loop.set_postfix(batch_loss=loss.item())
            
        avg_train_loss = running_loss / len(train_loader)
        train_acc = 100 * correct_train / total_train
        history['loss'].append(avg_train_loss)
        history['accuracy'].append(train_acc)
        
        # 검증 단계 (Validation Step)
        model.eval()
        running_val_loss = 0.0
        correct_val = 0
        total_val = 0
        
        val_loop = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Validation]")
        with torch.no_grad():
            for images, labels in val_loop:
                images, labels = images.to(device), labels.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                running_val_loss += loss.item()
                
                _, predicted = torch.max(outputs, 1) # 예측 클래스 인덱스
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()
                
                val_loop.set_postfix(batch_loss=loss.item())

        avg_val_loss = running_val_loss / len(val_loader)
        val_acc = 100 * correct_val / total_val
        history['val_loss'].append(avg_val_loss)
        history['val_accuracy'].append(val_acc)
        
        # 에포크별 결과 출력
        print(f"\n[Epoch {epoch+1}/{num_epochs}]")
        print(f"  Training Loss: {avg_train_loss:.4f}, Training Accuracy: {train_acc:.2f}%")
        print(f"  Validation Loss: {avg_val_loss:.4f}, Validation Accuracy: {val_acc:.2f}%")
    
    print("학습 완료!")
    
    # 모델 저장
    torch.save(model.state_dict(), model_save_path_pth)
    print(f"모델 가중치가 '{model_save_path_pth}'에 저장되었습니다.")
    
    # 히스토리 저장
    with open(history_filepath, 'wb') as file:
        pickle.dump(history, file)
    print(f"학습 히스토리가 '{history_filepath}'에 저장되었습니다.")

# 4. 모델 로드 및 평가 함수 (LoadModels)
def LoadModels():
    try:
        model = VGG16Transfer(num_classes=NUM_CLASSES)
        model.load_state_dict(torch.load(model_save_path_pth, map_location=device))
        model.to(device)
        print(f"모델이 '{model_save_path_pth}'에서 성공적으로 로드되었습니다.")
    except Exception as e:
        print(f"모델 로드 중 오류 발생: {e}")
        return False, None, None
    
    try:
        with open(history_filepath, 'rb') as file:
            history = pickle.load(file)
            print(f"학습 히스토리가 '{history_filepath}'에 성공적으로 불러왔습니다.")
    except Exception as e:
        # 히스토리 파일이 없거나 오류가 나면 학습을 다시 시작해야 할 수 있습니다.
        print(f"학습 히스토리 읽는 중 오류 발생: {e}")
        return False, None, None
    
    # 클래스 이름도 로드 시점이나 전역에서 정의되어야 합니다.
    # 여기서는 임시로 하드코딩된 리스트를 반환합니다.
    class_names=['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']
    
    return True, model, history, class_names

def drawChart(history):
    # 그래프 그리기
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    if 'accuracy' in history and 'val_accuracy' in history:
        plt.plot(history['accuracy'], label='Training Acc')
        plt.plot(history['val_accuracy'], label='Validation Acc')
        plt.title('Training and Validation Accuracy')
        plt.legend()
    else:
        plt.title('Accuracy data missing')

    plt.subplot(1, 2, 2)
    if 'loss' in history and 'val_loss' in history:
        plt.plot(history['loss'], label='Training Loss')
        plt.plot(history['val_loss'], label='Validation Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
    else:
        plt.title('Loss data missing')
        
    plt.show()



# label이 있는 데이터
# 5. 예측 함수
def Predict():
    success, loaded_model, history, class_names = LoadModels()
    if not success:
        return

    # test_dataset 생성 시 ImageNet 정규화 필요
    test_transforms = transforms.Compose([
        transforms.Resize((img_height, img_width)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    test_dataset = datasets.ImageFolder(test_dir, transform=test_transforms)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    loaded_model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        test_loop = tqdm(test_loader, desc="Test Evaluation")
        for images, labels in test_loop:
            images, labels = images.to(device), labels.to(device)
            # labels는 정수형이므로 .float().unsqueeze(1) 제거
            
            outputs = loaded_model(images)
            
            # 다중 클래스: Softmax 출력 (CrossEntropyLoss 사용 시)에서 가장 큰 값의 인덱스(클래스)를 예측값으로 사용
            _, predicted = torch.max(outputs, 1) 
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"\n테스트 데이터셋의 정확도: {accuracy:.2f}%")

import torch
import torch.nn as nn
from torchvision import transforms
import cv2
import numpy as np

# 주의: 이 함수를 사용하기 위해서는 
# loaded_model, img_height, img_width, device, class_names 변수가 
# 호출되는 곳에 정의되어 있어야 합니다.

# 비전 서비스
# 클라이언트 -> 사진찍어서 웹서버로 보냄 -> 웹서버(장고, 플라스크, fastAPI 등)
# 웹서버에서 만든 모델 불러오고, 받은 이미지를 넣어 예측(predict), 결과값 반환

# OpenCV로 이미지 한 개를 읽어서 테스트 해보기

# 6. 단일 이미지 예측 함수 (OpenCV 사용)
def predict_image(loaded_model, image_path, img_height, img_width, device, class_names):
    """
    OpenCV를 사용하여 단일 이미지 파일을 로드하고 PyTorch 모델로 예측을 수행합니다.
    (다중 클래스 분류에 맞게 수정됨)
    """
    # 1. 이미지 로드 (OpenCV 사용)
    img_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        return {"error": "Image Load Failed"}

    # BGR -> RGB 변환
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    # 전처리 파이프라인 (모델 훈련 시 사용한 정규화 포함)
    preprocess = transforms.Compose([
        transforms.ToPILImage(), # OpenCV/Numpy -> PIL Image로 변환
        transforms.Resize((img_width, img_height)),
        transforms.ToTensor(), # PIL Image -> Tensor, 0-1 정규화
        # VGG16을 위한 ImageNet 정규화
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    img_tensor = preprocess(img_rgb)
    
    # 배치 차원 추가: [C, H, W] -> [1, C, H, W]
    img_tensor = img_tensor.unsqueeze(0).to(device)

    # 3. 모델 예측
    loaded_model.eval()
    with torch.no_grad():
        output = loaded_model(img_tensor)

    # 4. 결과 해석 (다중 클래스 Softmax 출력 가정)
    
    # Softmax를 적용하여 확률 분포로 변환
    probabilities = torch.softmax(output, dim=1)[0]
    
    # 가장 높은 확률을 가진 클래스 인덱스 추출
    max_prob, predicted_index = torch.max(probabilities, 0)
    
    predicted_index = predicted_index.item()
    
    result = {
        "probability": max_prob.item(),
        "predicted_index": predicted_index,
        "predicted_class": class_names[predicted_index]
    }
    
    return result

def MainPredict():
    success, loaded_model, history, class_names = LoadModels()
    if not success:
        return
    
    # 예측할 이미지 경로 (경로를 실제 이미지 파일로 바꿔야 함!)
    filename = input("파일명 : ") 
    SAMPLE_IMAGE_PATH = "./dataset/seg_pred/"+ filename 

    prediction_result = predict_image(
        loaded_model, 
        SAMPLE_IMAGE_PATH, 
        img_height, 
        img_width, 
        device, 
        class_names
    )
    
    # 3. 결과 출력
    if "error" not in prediction_result:
        print("\n=== 단일 이미지 예측 결과 ===")
        print(f"예측 클래스: {prediction_result['predicted_class']}")
        print(f"최고 확률: {prediction_result['probability']:.4f}")
        print(f"클래스 인덱스: {prediction_result['predicted_index']}")
    else:
        print(f"\n예측을 실행할 수 없습니다: {prediction_result['error']}")


def LoadAndDraw():
    success, loaded_model, history, class_names = LoadModels()
    if success:
        drawChart(history)

# 메인 실행 부분
if __name__ == "__main__":
    while True:
        print("\n--- 메뉴 ---")
        print("1. 데이터 학습 (VGG16)")
        print("2. 모델 로드 및 시각화")
        print("3. 테스트 데이터셋 예측")
        print("4. 단일 이미지 예측")
        print("0. 종료")
        sel = input("선택: ")
        
        if sel == "1":
            DataIncrease()
        elif sel == "2":
            LoadAndDraw()
        elif sel == "3":
            Predict()
        elif sel == "4":
            MainPredict()
        elif sel == "0":
            break
        else:
            print("잘못된 입력입니다.")
