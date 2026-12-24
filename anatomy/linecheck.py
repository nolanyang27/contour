"""Lines are level curves of one field, so they can only touch where its slope is zero. Check the slope over a long stretch of the animation."""
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter
f=np.load('/root/w/data/field.npy'); c=f  # the shader reads the picture with the same smoothing curve (B-spline weights)
n=700; X,Y=np.meshgrid(np.linspace(-19,25,n),np.linspace(-22,22,n)); st=X[0,1]-X[0,0]; ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
edge=ss(-19,-13,X)*ss(25,18,X)*ss(-22,-15,Y)*ss(22,15,Y); low=9;hi=0;det=9
for t in np.linspace(0,240,61):
    qx=X+.42*(np.sin(Y*.34+t*.21)+.5*np.sin(Y*.19-t*.13)); qy=Y+.42*(np.cos(X*.30-t*.17)+.5*np.cos(X*.17+t*.11))
    h=map_coordinates(c,[(qy+23)/46*160-.5,(qx+20)/46*160-.5],order=3,prefilter=False,mode='nearest'); gy,gx=np.gradient(h,st); g=np.hypot(gx,gy)
    seen=(edge*ss(.1,.7,h)>.05); i=np.where(seen,g,9).argmin(); 
    if g.flat[i]<low: low=g.flat[i]; at=(X.flat[i].round(1),Y.flat[i].round(1),round(t))
    hi=max(hi,g[seen].max())
    a=.42*(.34*np.cos(Y*.34+t*.21)+.5*.19*np.cos(Y*.19-t*.13)); b=.42*(-.30*np.sin(X*.30-t*.17)-.5*.17*np.sin(X*.17+t*.11)); det=min(det,(1-a*b).min())
print('4 minutes of movement: smallest slope',round(low,2),'at',at,'largest',round(hi,2),'| line spacing',round(.72/hi,2),'to',round(.72/low,2),'cm | fold check',round(det,3),'(must stay above 0)')
