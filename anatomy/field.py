"""The field behind the flowing lines: how far each point of the middle plane is from the mouth and throat, softened.
Lines of equal value never cross, and they wrap round the jaw, the chin and the back of the throat."""
import numpy as np, json, subprocess
from scipy.ndimage import gaussian_filter, distance_transform_edt
from PIL import Image, ImageDraw
X0,Y0,SIZE,N,UP=-20.,-23.,46.,160,8
wall=json.loads(subprocess.run(['node','--input-type=module','-e',"import {wall} from '/root/w/site/web/js/tract.js'; console.log(JSON.stringify(wall.map(p=>[p.x,p.y,p.s])))"],capture_output=True,text=True).stdout)
roof=[(x,y) for x,y,s in wall if s<.845]
cav=[(-5.,-30.),(-1.7,-12.),(-1.,-9.),(-.55,-7.4)]+roof+[(8.2,-.4),(9.2,-1.0),(9.7,-1.3),(9.2,-2.0),(8.2,-2.9),(7.1,-3.1),(6.,-3.9),(4.7,-4.4),(3.3,-5.1),(2.3,-5.9),(1.7,-6.8),(1.5,-7.6),(1.35,-9.),(.75,-12.),(-1.,-30.)]
P=lambda p:[((x-X0)/SIZE*N*UP,(y-Y0)/SIZE*N*UP) for x,y in p]
pad=6*UP*4; im=Image.new('L',(N*UP+2*pad,)*2,0); ImageDraw.Draw(im).polygon([(a+pad,b+pad) for a,b in P(cav)],fill=1)
m=np.array(im)>0; d=(distance_transform_edt(~m)-distance_transform_edt(m))*SIZE/(N*UP)
near=gaussian_filter(d,.55/SIZE*N*UP); far=gaussian_filter(d,1.7/SIZE*N*UP); t=np.clip((d-1)/5,0,1); t=gaussian_filter(t*t*(3-2*t),1./SIZE*N*UP); f=near*(1-t)+far*t
f=f[pad:-pad,pad:-pad].reshape(N,UP,N,UP).mean((1,3)); f=np.clip(f,-1,31)
gy,gx=np.gradient(f,SIZE/N); g=np.hypot(gx,gy); out=f>.4
print('field',f.shape,f.min().round(2),f.max().round(2),'slope where lines are drawn: min',g[out].min().round(3),'max',g[out].max().round(3))
np.save('/root/w/data/field.npy',f)
