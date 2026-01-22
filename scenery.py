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
from torchvision import datasets, transforms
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

base_dir = './dataset'  #65.9%

#base_dir = './data/flowers2'   #62.27 
train_dir = os.path.join(base_dir, 'seg_train')
validation_dir = os.path.join(base_dir, 'seg_test')
test_dir = os.path.join(base_dir, '--') # 예측 있는 val과 test 있을 때 사용하기

model_save_path_pth = 'scenery_model.pth'
history_filepath = 'scenery_history.pkl'
# 케라스 학습 도중의 각 에포크마다의 정확도, 손실값들을 저장하기 위한 파일명

batch_size = 16
img_height = 180
img_width = 180
num_epochs = 5 # 예시로 epoch 수를 30으로 설정했습니다.
learning_rate = 0.001 # learning_rate 추가

# GPU 사용 가능 여부 확인
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"사용 중인 디바이스: {device}")


# 2. PyTorch 모델 정의 (CNN)(신경망 설계)
class ConvNet(nn.Module):
    def __init__(self):
        super(ConvNet, self).__init__()
        # 입력값이 3(색정보)
        # 필터가 32개 만들어짐
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # 이미지크기 90*90
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # 이미지크기 45*45
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # 이미지크기 22.5 -> 22*22

        # Flatten 후 크기: 128 * 22 * 22 (필터개수*사이즈)
        self.fc1 = nn.Linear( 128 * 22 * 22 , 512)
        self.dropout = nn.Dropout(0.5) 
        self.fc2 = nn.Linear(512, 258)
        self.fc3 = nn.Linear(258, 6) # 클래스 종류 6개
        self.relu = nn.ReLU()
        

    def forward(self, x):
        x = self.pool1(self.relu(self.conv1(x)))
        x = self.pool2(self.relu(self.conv2(x)))
        x = self.pool3(self.relu(self.conv3(x)))

        x = x.view(-1, 128 * 22 * 22 )
        
        x = self.relu(self.fc1(x))
        x = self.dropout(x) # 과대적합 막기 위해
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# 3. 데이터 로딩 및 학습 함수 (검증 단계 및 출력 추가)
# 폴더 지정하며면, 그 폴더를 읽어서, 그 하위 폴더에 대해 자동으로 라벨링을 해줌.(dataset.ImageFolder)
def DataIncrease():
    # 데이터 증강 및 전처리 파이프라인
    #폴더로 부터 파일을 읽어와야 한다. 그러기 전에 파일을 
    # 폴더로부터 파일을 읽을 때 해야 할 작업을 Compose 파이프라인에 transforms 객체를 만들어 전달
    train_transforms = transforms.Compose([
        transforms.Resize((img_height, img_width)), #모든 이미지의 크기를 맞춘다, 입력뎅ㅣ터 크기 통일
        transforms.RandomHorizontalFlip(p=0.5),  #이미지를 50%의 확률(p=0.5)로 무작위로 수평 반전 이는 모델이 왼쪽/오른쪽 방향에 덜 민감하게 만듬
        transforms.RandomRotation(10), #이미지를 무작위로 -10도에서 +10도 사이로 회전시킵니다.
        transforms.ToTensor(), #PIL Image 형태의 데이터를 PyTorch가 처리할 수 있는 텐서(Tensor)로 변환합니다, 자동으로 0~1사이로 정규화
    ])

    #검증 데이터 전처리 (val_transforms)검증 단계에서는 데이터의 정확한 성능을 측정해야 하므로 무작위 변환을 피합니다.
    # resize랑, totensor만
    val_transforms = transforms.Compose([
        transforms.Resize((img_height, img_width)),
        transforms.ToTensor(),
    ])

    # 데이터셋 불러오기
    #datasets.ImageFolder: torchvision에서 제공하는 매우 유용한 클래스입니다.
    #train_dir과 같이 클래스별로 하위 폴더가 구성된 디렉토리 경로(예: train/cats, train/dogs)를 받습니다.
    #자동으로 하위 폴더 이름을 클래스 레이블로 인식하고, 폴더 내의 이미지 파일을 찾아서 지정된 transform 파이프라인을 적용합니다.

    train_dataset = datasets.ImageFolder(train_dir, transform=train_transforms)
    val_dataset = datasets.ImageFolder(validation_dir, transform=val_transforms)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    model = ConvNet().to(device) # 장비에 맞춰서 (cpy or gpu) Convnet 모델 사용
    criterion = nn.CrossEntropyLoss() 
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    history = {'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': []}

    print("PyTorch 모델 학습 시작...")
    for epoch in range(num_epochs):
        # 훈련 단계 (Training Step)
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        # 진행바 객체 만들기
        train_loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        #훈련중인 부분을 보이게 하려고 한다. 
        for images, labels in train_loop:
            images, labels = images.to(device), labels.to(device)
            #labels = labels.float().unsqueeze(1) - 이진분류일때
            
            optimizer.zero_grad() # 경사하강법 시작전에 기존값 삭제
            outputs = model(images) # 모델 객체를 통해서 출력값 가져오고, forward가 호출됨
            loss = criterion(outputs, labels) # 손실값 계산
            loss.backward() # 역전파
            optimizer.step() # 줄치 업데이트
            
            running_loss += loss.item() # 손실값 더하고
            # 이진분류일 땐 predicted = (outputs > 0.5).float()
            # 다중분류일 땐 확률값 모아서(append), MAX값 인덱스 추출(값이 제일 큰 데이터의 위치값)
            _, predicted = torch.max(outputs.data, 1) 
            total_train += labels.size(0)
            # 실제 lbaels == ptrdicted (True, True, Flase...)
            # C언어 boollean 타입 없음 True=1, False=0
            # sum()함수가 1의 개수를 합한다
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
                #labels = labels.float().unsqueeze(1)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                running_val_loss += loss.item()
                
                #predicted = (outputs > 0.5).float()- 이진분류일때
                _, predicted = torch.max(outputs.data, 1) 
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
    # model.state_dict() -> 가중치
    torch.save(model.state_dict(), model_save_path_pth)
    print(f"모델 가중치가 '{model_save_path_pth}'에 저장되었습니다.")
    
    # 히스토리 저장
    with open(history_filepath, 'wb') as file:
        pickle.dump(history, file)
    print(f"학습 히스토리가 '{history_filepath}'에 저장되었습니다.")

# 4. 모델 로드 및 평가 함수 (LoadModels)
def LoadModels():
    # 예상할 수 있는 에러 : if문으로 처리
    # 예상할 수 없는 에러 : try-except처리
    # try 문에는 정상적인 코드 넣기. 이 코드를 보호할 거임
    # except 문에는 에러가 났을 경우 상정하여 에러시 할 작동을 넣기(ex. 에러문구 예쁘게)
    # 파이선에서는 Exception이라는 클래스 제공해줌.
    try:
        #모델의 상태 딕셔너리(state_dict)**를 불러옵니다. 이 딕셔너리에는 모델의 학습된 모든 가중치와 편향이 키-값 쌍으로 포함되어 있습니다.
        #참고: torch.load는 저장 장치(CPU/GPU)에 관계없이 딕셔너리 형태의 데이터를 메모리로 불러옵니다.
        #model.load_state_dict(...): 생성된 빈 모델 인스턴스(model)에 불러온 가중치와 편향 값들을 적용하여, 모델을 학습이 완료된 상태로 만듭니다.

        model = ConvNet() # 객체 만들고
        model.load_state_dict(torch.load(model_save_path_pth)) # 저장했던 가중치를 불러와서
        # 방근 만든 모델에 합친다 (모델 재조립) -> 내가 만들었던 모델 뿐만 아니라 남이 만든 모델도 쓸 수 있음
        model.to(device)

        print(f"모델이 '{model_save_path_pth}'에서 성공적으로 로드되었습니다.")
    except Exception as e:
        print(f"모델 로드 중 오류 발생: {e}")
        return False, None, None
    
    try:
        # 파일을 읽고 쓸 때, 파일을 읽고 열고 닫아야 함. -> 처리 안하면 연 상태로 계속 감
        # with 구문 사용시, with구문이 끝나면 자동으로 파일이 닫힌다
        with open(history_filepath, 'rb') as file:
            history = pickle.load(file)
            print(f"학습 히스토리가 '{history_filepath}'에 성공적으로 불러왔습니다.")
    except Exception as e:
        print(f"학습 히스토리 읽는 중 오류 발생: {e}")
        # 히스토리 파일이 없거나 오류가 나면 그래프를 그릴 수 없으므로 False 반환
        return False, None, None
    
    return True, model, history 

def drawChart(history):
    # 클린코드 팁
    # 에러처리는 앞부분에, 성공가정한 부분은 뒷부분에
    # else 구문 사용하지말고 if - return으로 마무리하면 함수가 종료됨.
    # exit(): 프로그램 종료, return: 해당함수만 종료
    # 성공적일 땐 알아서 처리되도록
    if history == None:
        print(history_filepath + '가 존재하지 않습니다')
        return
    
    # 그래프 그리기
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1) # 행의개수, 열의개수, 면의 번호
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

    return 

def LoadAndDraw():
    success, loaded_model, history = LoadModels()
    drawChart(history)


# label이 있는 데이터
# 5. 예측 함수
def Predict():
    success, loaded_model, history = LoadModels()
    if not success:
        return

    test_transforms = transforms.Compose([
        transforms.Resize((img_height, img_width)),
        transforms.ToTensor(),
    ])

    test_dataset = datasets.ImageFolder(test_dir, transform=test_transforms)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    loaded_model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            #labels = labels.float().unsqueeze(1)
            
            outputs = loaded_model(images)
            #predicted = (outputs > 0.5).float()- 이진분류일때
            _, predicted = torch.max(outputs.data, 1) 
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"테스트 데이터셋의 정확도: {accuracy:.2f}%")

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

## 새로운 이미지에 대해 opencv+ 예측
import torch.nn.functional as F
def predict_image(loaded_model, image_path, img_height, img_width, device, class_names=None):
    """
    OpenCV를 사용하여 단일 이미지 파일을 로드하고 PyTorch 모델로 예측을 수행합니다.

    Args:
        loaded_model (nn.Module): 이미 로드된 PyTorch 모델 (eval() 모드여야 함).
        image_path (str): 예측할 이미지 파일의 전체 경로.
        img_height (int): 모델이 요구하는 이미지 높이.
        img_width (int): 모델이 요구하는 이미지 너비.
        device (torch.device): 모델이 위치한 장치 (CPU 또는 CUDA).
        class_names (list, optional): [0번 클래스 이름, 1번 클래스 이름] 리스트. 기본값은 None.

    Returns:
        dict: 예측 확률, 예측 인덱스, 예측 클래스 이름(제공된 경우)을 담은 딕셔너리.
    """
    
    # 1. 이미지 로드 (OpenCV 사용)
    img_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        print(f"오류: 이미지를 로드할 수 없습니다. 경로를 확인하세요: {image_path}")
        return {"error": "Image Load Failed"}

    # BGR -> RGB 변환
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    # 2. 전처리 (모델 입력 형식에 맞추기)
    # 크기 조정 (Resize)
    img_resized = cv2.resize(img_rgb, (img_width, img_height), interpolation=cv2.INTER_LINEAR)
    
    # Numpy 배열 -> Tensor 변환 (정규화 포함)
    img_tensor = transforms.ToTensor()(img_resized)
    
    # 배치 차원 추가: [C, H, W] -> [1, C, H, W]
    img_tensor = img_tensor.unsqueeze(0) # 강제로 4차원 만들기
    
    # 장치 이동
    img_tensor = img_tensor.to(device)

    # 3. 모델 예측
    loaded_model.eval() # 평가 모드 설정
    with torch.no_grad():
        output = loaded_model(img_tensor)

    # 4. 결과 해석 (이진 분류 Sigmoid 가정)
    
    
    # Softmax를 적용하여 확률 분포로 변환
    # 학습할 때는 cross entropy에서 자동으로 softmax 호출해줬지만
    # 지금은 손실함수 사용 안하기 때문에, softmax를 수동으로 설정해줘야 함
    # softmax : 가중치를 다 합하면 1보다 큰 값임 -> 가중치를 다 합해서 1이 되게 함 -> 확률 분포로 반환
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
    success, loaded_model, history = LoadModels()
    if not success:
        return
    
    # 예측할 이미지 경로 (경로를 실제 이미지 파일로 바꿔야 함!)
    # 이미지 하나씩 말고 폴더 안에 있는 이미지 싹 다 돌리고 그 결과 저장하려고 함
    folder_path = "./dataset/seg_pred"

    class_names=['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']
    results = []

    for filename in os.listdir(folder_path):
        if not filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
            continue

        image_path = os.path.join(folder_path, filename)

        prediction_result = predict_image(
            loaded_model, 
            image_path, 
            img_height, 
            img_width, 
            device, 
            class_names
        )

        # 에러 없이 예측 잘 된 경우, 그 결과 저장
        if "error" not in prediction_result:
            results.append({
                "filename" : filename,
                "predicted_class" : prediction_result["predicted_class"],
                "predicted_index" : prediction_result['predicted_index'],
                "probability" : prediction_result['probability']
            })
        else:
            print(f"에러 {filename}: {prediction_result['error']}")



    # 결과 데이터프레임에 넣기
    if len(results) == 0:
        print('예측 결과 없음. 폴더나 경로 이미지 파일 확인요')

    df_results = pd.DataFrame(results)
    print('\n 예측결과 상위 10개\n')
    print(df_results.head(10))

    output_cv_path = "scenery_prediction_results.csv"
    df_results.to_csv(output_cv_path, index=False, encoding='utf-8-sig')
    print(f'\n전체 예측 결과 저장 완료: {output_cv_path}')


# 메인 실행 부분
if __name__ == "__main__":
    set_seed(42)
    while True:
        print("\n--- 메뉴 ---")
        print("1. 데이터 학습")
        print("2. 모델 로드 및 시각화")
        print("3. 예측하기")
        print("4. Open CV + 예측하기")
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

#  예측결과 상위 10개

#     filename predicted_class  predicted_index  probability
# 0     63.jpg         glacier                2     0.469556
# 1  24084.jpg        mountain                3     0.759348
# 2  13628.jpg         glacier                2     0.416598
# 3   3578.jpg          forest                1     0.998973
# 4  10321.jpg       buildings                0     0.994919
# 5  10447.jpg          forest                1     0.674850
# 6  12250.jpg         glacier                2     0.994406
# 7   1409.jpg          forest                1     0.999992
# 8  23099.jpg             sea                4     0.846776
# 9   9041.jpg             sea                4     0.925669

# 전체 예측 결과 저장 완료: scenery_prediction_results.csv