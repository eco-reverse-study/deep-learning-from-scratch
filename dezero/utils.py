import os
import subprocess

from dezero import Variable


def _dot_var(v, verbose=False):
    dot_var = '{} [label="{}", color=orange, style=filled]\n'

    name = '' if v.name is None else v.name

    if verbose and v.data is not None:
        if v.name is not None:
            name += ': '

        name += str(v.shape) + ' ' + str(v.dtype)

    return dot_var.format(id(v), name)


def _dot_func(f):
    dot_func = '{} [label="{}", color=lightblue, style=filled, shape=box]\n'

    txt = dot_func.format(id(f), f.__class__.__name__)

    dot_edge = '{}->{}\n'

    # 입력 Variable → Function
    for x in f.inputs:
        txt += dot_edge.format(id(x), id(f))

    # Function → 출력 Variable
    for y in f.outputs:
        txt += dot_edge.format(id(f), id(y()))

    return txt


def get_dot_graph(output, verbose=True):
    txt = ''
    funcs = []
    seen_set = set()

    def add_func(f):
        if f is not None and f not in seen_set:
            funcs.append(f)
            seen_set.add(f)

    # 출력 Variable의 creator부터 탐색
    add_func(output.creator)

    txt += _dot_var(output, verbose)

    # 계산 그래프 역방향 탐색
    while funcs:
        func = funcs.pop()

        txt += _dot_func(func)

        for x in func.inputs:
            txt += _dot_var(x, verbose)

            if x.creator is not None:
                add_func(x.creator)

    return 'digraph g{\n' + txt + '}'


def plot_dot_graph(output, verbose=True, to_file='graph.png'):
    # 1. DOT 문자열 생성
    dot_graph = get_dot_graph(output, verbose)

    # 2. DOT 파일 저장 경로
    # 실행하는 컴퓨터의 홈 폴더 아래 .dezero (윈도우: C:\Users\이름\.dezero)
    tmp_dir = os.path.join(os.path.expanduser('~'), '.dezero')
    os.makedirs(tmp_dir, exist_ok=True)

    graph_path = os.path.join(tmp_dir, 'tmp_graph.dot')

    # 3. DOT 파일 저장
    with open(graph_path, 'w') as f:
        f.write(dot_graph)

    # 4. 이미지 확장자 추출
    extension = os.path.splitext(to_file)[1][1:]

    # 5. Graphviz 실행
    cmd = [
        'dot',
        graph_path,
        '-T', extension,
        '-o', to_file
    ]

    subprocess.run(cmd, check=True)


    # 6. 주피터에서 실행 중이면 이미지를 바로 보여주기
    try:
        from IPython import display
        return display.Image(filename=to_file)
    except ImportError:
        pass