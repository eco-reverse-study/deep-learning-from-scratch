import sys
import importlib
import numpy as np

# 1. 프로젝트 경로 설정 (이 파일 위치 기준 상위 폴더 = 저장소 루트)
if '__file__' in globals():
    import os
    PROJECT_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    sys.path.insert(0, PROJECT_PATH)

# 2. 기존 DeZero 모듈 캐시 제거
for name in list(sys.modules.keys()):
    if name == 'dezero' or name.startswith('dezero.'):
        del sys.modules[name]

# 3. 모듈 탐색 캐시 갱신
importlib.invalidate_caches()

# 4. DeZero import
import dezero
from dezero import Variable
from dezero.utils import plot_dot_graph

# 실제 import 경로 확인
print("현재 import된 DeZero:", dezero.__file__)
print("현재 import된 utils:", dezero.utils.__file__)


# 5. Goldstein-Price 함수
def goldstein(x, y):
    z = (
        1 + (x + y + 1)**2
        * (19 - 14*x + 3*x**2 - 14*y + 6*x*y + 3*y**2)
    ) * (
        30 + (2*x - 3*y)**2
        * (18 - 32*x + 12*x**2 + 48*y - 36*x*y + 27*y**2)
    )

    return z


# 6. Variable 생성
x = Variable(np.array(2.0))
y = Variable(np.array(3.0))

x.name = 'x'
y.name = 'y'

# 7. 함수 계산
z = goldstein(x, y)
z.name = 'z'

# 8. 계산 그래프 시각화
plot_dot_graph(z, verbose=False, to_file='goldstein.png')



# a = Variable(np.array(2.0))
# b = Variable(np.array(3.0))
# c = a * b
# d = c + a
# a.name='a'
# b.name='b'
# c.name='c'
# d.name='d'

# x=Variable(np.array(1.0))
# y=x+1
# x.name= 'x'
# y.name = 'y'
