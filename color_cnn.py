import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# 1. 하이퍼파라미터 설정
batch_size = 64
learning_rate = 0.001  #학습률
epochs = 5 
#장치 gpu가 없으면 cpu에서 작동하라 
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 2. 데이터 준비
# 이미지 전처리를 위한 변환(Transform) 정의
transform = transforms.Compose([
    transforms.ToTensor(),  # PIL 이미지를 PyTorch 텐서로 변환 (0~1 사이 값)
    transforms.Normalize((0.5,), (0.5,)) 
    # 텐서를 평균 0.5, 표준편차 0.5로 정규화
])

# MNIST 학습 데이터셋 다운로드 및 로드
train_dataset = datasets.CIFAR100(root='./data', train=True, transform=transform, download=True)
train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)

# MNIST 테스트 데이터셋 다운로드 및 로드
test_dataset = datasets.CIFAR100(root='./data', train=False, transform=transform, download=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=False)

# 3. 모델 정의 (CNN)
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # 첫번째 채널값 1:흑백, 3:컬러
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)

        # 64 * 8 * 8: 두 번의 2x2 풀링을 거친 후의 특징 맵 크기입니다. 
        # 32 * 32 = 16 X 16 = 8 X 8. 
        # 채널은 64개이므로 64 X 8 X 8개의 특징이 완전 연결 레이어의 입력이 됩니다.

        self.fc1 = nn.Linear(64 * 8 * 8, 128)  # 32x32 -> 16x16 -> 8x8
        self.fc2 = nn.Linear(128, 100)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.maxpool(x)  # 16*16로 줄어든다
        
        x = self.conv2(x)
        x = self.relu(x)
        x = self.maxpool(x)  # 32*32로 줄어든다
        x = x.view(x.size(0), -1)  # 텐서 평탄화
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# 모델, 손실 함수, 옵티마이저 초기화
model = SimpleCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# 4. 모델 학습
def train_model():
    model.train()  # 모델을 학습 모드로 설정
    for epoch in range(epochs):
        running_loss = 0.0
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            # 그라디언트 초기화
            optimizer.zero_grad()

            # 순전파 (Forward pass)
            outputs = model(images)
            loss = criterion(outputs, labels)

            # 역전파 및 가중치 업데이트
            loss.backward()
            optimizer.step()

            running_loss += loss.item() #내부에 저장된 단일 값(스칼라 값)을 표준 Python 숫자로 추출
            if (i+1) % 100 == 0:
                print(f'Epoch [{epoch+1}/{epochs}], Step [{i+1}/{len(train_loader)}], Loss: {running_loss/100:.4f}')
                running_loss = 0.0
    print('학습 완료!')

# 5. 모델 평가
def evaluate_model():
    model.eval()  # 모델을 평가 모드로 설정
    with torch.no_grad():  # 그라디언트 계산 비활성화
        correct = 0
        total = 0
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total
        print(f'테스트 데이터셋 정확도: {accuracy:.2f}%')

# 학습 및 평가 실행
if __name__ == '__main__':
    train_model()
    evaluate_model()