import cv2
import os
import shutil

# 입력, 출력 폴더 설정
# flowers_ 의 하위폴더를 검색하고, 각 폴더별로 이미지 검색하여 노이즈 제거후 복사 -> 코딩 어려움
# flowers_ => flowers2 : 폴더를 하나씩 지정하면 해당 폴더의 데이터만 노이즈제거 후 복사하기 
# 노이즈 제거 -> 사전처리라서 훈련데이터셋 및 테스트데이터셋도 둘다 해야함

def removeNoiz(foldername="daisy",train="train"):
    input_folder = "./data/flowers_/"+train
    output_folder = "./data/flowers2/"+train

    in_path = os.path.join(input_folder, foldername)
    out_path = os.path.join(output_folder, foldername)
    if os.path.exists(out_path): # 이미 해당 경로가 존재하면
        shutil.rmtree(out_path) # 전부 삭제
   
    os.makedirs(out_path, exist_ok=True)

    # 폴더 내 모든 파일 반복
    print(os.listdir(in_path))
    for filename in os.listdir(in_path):
        print(filename)
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            img_path = os.path.join(in_path, filename)
            img = cv2.imread(img_path)

            # 노이즈 제거 (가우시안 블러)
            denoised = cv2.GaussianBlur(img, (5, 5), 0)

            #denoised = cv2.bilateralFilter(img, 9, 75, 75)
            # 결과 저장
            output_path = os.path.join(out_path, filename)
            cv2.imwrite(output_path, denoised)

            print(f"Processed: {filename}")


removeNoiz("daisy")
removeNoiz("dandelion")
removeNoiz("rose")
removeNoiz("sunflower")
removeNoiz("tulip")

removeNoiz("daisy", "test")
removeNoiz("dandelion", "test")
removeNoiz("rose", "test")
removeNoiz("sunflower", "test")
removeNoiz("tulip", "test")