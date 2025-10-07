import inspect
import torchvision.datasets as d

print('EMNIST class is at:', inspect.getsourcefile(d.EMNIST))
try:
    src = inspect.getsource(d.EMNIST)
    print('\n'.join(src.splitlines()[:400]))
except Exception as e:
    print('Could not get source:', e)

# Try to show constants in mnist module
import torchvision.datasets.mnist as mn
print('\nMNIST module file:', inspect.getsourcefile(mn))
try:
    print('\n'.join(inspect.getsource(mn).splitlines()[:400]))
except Exception as e:
    print('Could not show mnist source:', e)
