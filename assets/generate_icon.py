"""Draw the application's compact waveform/document mark at desktop icon sizes."""
from pathlib import Path
from PIL import Image, ImageDraw

def draw_icon(size=256):
    s=1024
    image=Image.new('RGBA',(s,s),(0,0,0,0))
    d=ImageDraw.Draw(image)
    d.rounded_rectangle((32,32,992,992),radius=220,fill='#D9B978')
    d.rounded_rectangle((104,104,920,920),radius=164,fill='#171B23')
    for x,top,bottom in [(270,360,560),(400,245,675),(530,320,600)]:
        d.rounded_rectangle((x,top,x+72,bottom),radius=36,fill='#E8C987')
    for y,width in [(375,180),(505,180),(635,125)]:
        d.rounded_rectangle((665,y,665+width,y+45),radius=22,fill='#F4F1E9')
    return image.resize((size,size),Image.Resampling.LANCZOS)

def main():
    folder=Path(__file__).parent
    image=draw_icon()
    image.save(folder/'icon.png')
    for filename in ('icon.ico','icon-v2.ico'):
        image.save(folder/filename,format='ICO',sizes=[(s,s) for s in (16,24,32,48,64,128,256)])
if __name__=='__main__': main()
