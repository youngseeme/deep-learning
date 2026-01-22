#pip 
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

# 1. 하이퍼파라미터 설정
# GPU 사용 가능 여부 확인
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 모델에 사용될 주요 값 정의
# 수정 될만한 것들을 여기서 모아 미리 정의해서, 수정하려고 할 때 다시 여기와서 수정ㄱㄱ
input_size = 32*32*3  # 3차원(32*32 크기 이미지, 컬러1차원 추가하여 총 3차원)
hidden_size = 500 # 은닉층의 노드 수
num_classes = 100  # 0~99까지 100개 클래스
num_epochs = 10    # 전체 데이터셋을 10회 반복 학습
batch_size = 100  # 한 번에 처리할 데이터의 수
learning_rate = 0.001 # 학습률

# 2. 데이터셋 로드 및 전처리
# CIFAR100 학습용 데이터셋
# 토치 비전 라이브러리에서 CIFAR100 데이터셋을 제공함.
# CIFAR100 학습용 데이터셋
train_dataset = torchvision.datasets.CIFAR100(root='./data', #root: 데이터 불러서 어디에 놓을 건지
                                        train=True, # train data 갖고 올 거다
                                        transform=transforms.ToTensor(),  # 이미지를 텐서로 변환
                                        download=True) # 폴더에 저장됨

# CIFAR100 테스트용 데이터셋
test_dataset = torchvision.datasets.CIFAR100(root='./data', 
                                        train=False, 
                                        transform=transforms.ToTensor())

# 데이터를 배치 단위로 묶어주는 데이터 로더(이터레이더(반복) 역할, 정해진 batch size만큼 가져옴)
train_loader = torch.utils.data.DataLoader(dataset=train_dataset, 
                                        batch_size=batch_size, 
                                        shuffle=True)
# 사이킷런은 기본이 셔플이지만, 파이토치라이브러리에는 없기 때문에 별도로 설정해준다. train만 셔플해주면 됨.

test_loader = torch.utils.data.DataLoader(dataset=test_dataset, 
                                        batch_size=batch_size, 
                                        shuffle=False)

# 3. 완전 연결 신경망 모델 정의
class NeuralNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(NeuralNet, self).__init__()
        # 첫 번째 완전 연결층: 32*32 -> 500 (피쳐개수, 히든으로 출력개수)
        self.fc1 = nn.Linear(input_size, hidden_size) 
        # ReLU 활성화 함수
        self.relu = nn.ReLU()
        # 두 번째 완전 연결층: 500 -> 100 (클래스 수)
        self.hidden_layer = nn.Linear(500, hidden_size) # 히든 레이어 추가
        self.fc2 = nn.Linear(hidden_size, num_classes)
    
    def forward(self, x):
        # 이미지를 1차원 벡터로 펼치기 (batch_size, 1, 32, 32) -> (batch_size, 784)
        x = x.reshape(-1, input_size)
        out = self.fc1(x)
        out = self.relu(out)
        out = self.hidden_layer(out)
        out = self.relu(out)
        out = self.fc2(out)
        return out

# 모델 객체 생성 및 디바이스(CPU/GPU)에 할당
model = NeuralNet(input_size, hidden_size, num_classes).to(device)

# 4. 손실 함수와 옵티마이저 정의
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# 5. 모델 학습
print("학습 시작...")
total_step = len(train_loader)
for epoch in range(num_epochs):
    for i, (images, labels) in enumerate(train_loader):
        # 데이터를 지정된 디바이스로 이동
        #images = images.to(device) # GPU 쓸 거면 주석 해제하삼
        #labels = labels.to(device)

        # 순전파(Forward Pass)
        outputs = model(images)
        loss = criterion(outputs, labels)

        # 역전파(Backpropagation) 및 최적화
        optimizer.zero_grad() # 기울기 초기화
        loss.backward()       # 역전파를 통해 기울기 계산
        optimizer.step()      # 가중치 업데이트

        if (i+1) % 100 == 0: # 100마다 출력
            print (f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{total_step}], Loss: {loss.item():.4f}')

# 6. 모델 테스트
# 테스트 단계에서는 기울기를 계산할 필요가 없으므로 torch.no_grad()를 사용해 메모리 절약
with torch.no_grad():
    correct = 0
    total = 0
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f'테스트 데이터셋의 정확도: {accuracy:.2f}%')

print("학습 완료!")