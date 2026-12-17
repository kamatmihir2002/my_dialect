import torch

#######################################
# base case
a = torch.rand((100,))
b = torch.rand((100,))

l = torch.logaddexp(a, b)
print("1", l)
#######################################
# broadcasting cases
a = torch.tensor([2.0])
b = torch.rand((100,))

l = torch.logaddexp(a, b)
print("2a", l)

a = torch.tensor([2.0])
b = torch.rand((100,))

l = torch.logaddexp(b, a)
print("2b", l)
#######################################
# integer-float input case
a = torch.randint( low = -100, high = 100, size = (100,))
b = torch.rand((100,))

l = torch.logaddexp(a, b)
print("3a", l)

a = torch.randint( low = -100, high = 100, size = (100,))
b = torch.rand((100,))

l = torch.logaddexp(b, a)
print("3b", l)

#######################################
# Integer input with float16 output
a = torch.randint( low = -100, high = 100, size = (100,))
b = torch.rand((100,))
out = torch.zeros((100,), dtype = torch.float16)
l = torch.logaddexp(b, a, out=out)
print("4a", l)


a = torch.randint( low = -100, high = 100, size = (100,))
b = torch.rand((2, 5, 100,))
out = torch.zeros((2, 5, 100,), dtype = torch.float16)
l = torch.logaddexp(b, a, out=out)
print("4b", l)

#######################################
# integer output - error
a = torch.randint( low = -100, high = 100, size = (2, 1, 100,))
b = torch.rand((100,))
out = torch.zeros((100,), dtype = torch.int32)
try:
    l = torch.logaddexp(b, a, out=out)
    print("5", l)
except RuntimeError as e:
    print(e)





