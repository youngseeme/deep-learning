# pillow 이미지 라이브러리
import PIL.Image as pilimg
import numpy as np
import matplotlib.pyplot as plt  # 이미지를 넣을 공간을 제공
 

# image 읽기 
# 경로에서 . 점은 현재 프로그램이 가동중인 폴더, 즉 내폴더임.
# 절대경로는 계속해서 바뀔 수 있기 때문에, 상대경로 설정해서 같이 갖고 다니는 게 좋음.
# .. 점 두 개는 부모폴더, 나보다 하나 위 상위폴더,  ../../ 나보다 두 개 위 폴더
# 경로를 나타내는 문자 linux / , windows \ (역슬래시), 한글폰트에서는 원화 ₩
# 역슬래시 : 파이썬에서 이스케이프 문자 \n \t 같은. 그럴 땐 r' ' 이렇게 쓰거나 \\images\\ 이렇게 두 개 쓰삼
im = pilimg.open("./images/cat1.jpg")
  
# 이미지 출력
im.show()
 
#이미지를 -> ndarray로 바꿔보자 
pix = np.array(im) 

print(pix[:10])
print(pix.shape )

for i in range(0, pix.shape[0]):
    for j in range(0, pix.shape[1]):
        print("{0}  ".format(pix[i,j]), end=' ')
    print()


