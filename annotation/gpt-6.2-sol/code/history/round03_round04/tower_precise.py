from tower_dense import *
def bounds(x):
    return list(range(x-10,x+13,4))
targets={}
for i,c in {4:503,28:301,34:657,53:506,61:492,68:289,97:505,109:505,114:505,118:550,139:523,145:650,156:512,193:290,203:506,210:505,217:505,226:320,241:505,265:505,270:715,305:685,308:764,321:275}.items():
    targets[i]=bounds(c)
for i,c in {97:689,109:677,203:729}.items():
    targets[i]+=bounds(c)
draw(targets,prefix='precise')
