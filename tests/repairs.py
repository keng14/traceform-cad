from pathlib import Path
import sys,json,math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import app,detail
import numpy as np
import cv2 as cv
def test():
 for g,expected in [(226,1),(255,0)]:
  im=np.full((75,110),255,np.uint8)
  im[35,10:101]=g
  seg=detail.segments([[[10,35],[40,35]],[[71,35],[100,35]]],im,np.ones_like(im,bool),np.zeros_like(im))
  assert len(seg)==expected,seg
 im=np.full((110,110),255,np.uint8)
 im[45,10:101]=225
 im[41:50,49:59]=255
 text=np.zeros_like(im);text[35:65,36:74]=1
 assert detail.segments([[[10,45],[40,45]],[[70,45],[100,45]]],im,np.ones_like(im,bool),text)
 assert not detail.segments([[[10,45],[40,45]],[[70,45],[100,45]]],im,np.ones_like(im,bool),np.zeros_like(im))
 print('synthetic checks passed')
test()
