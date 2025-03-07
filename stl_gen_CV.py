# this program is used to generate the stl files from the images
# This provides the function to get the shapes from the image
import numpy as np
import cadquery as cq
from shapely.geometry import LineString
from shapely.ops import unary_union
from cqkit import *
import cv2 as cv
from torchvision import transforms

def detect_largest(image):
    pass

def get_shapes(image:np.ndarray,margin=10): 
    '''
    Get the shapes from the image
    def get_shapes(image):
    1. Inverse the image
    2. Add a frame to the image
    3. Apply gaussian blur
    4. Apply thresholding
    5. Get the contours
    6. Draw the contours
    7. Return the shapes, contours, and the image
    '''
    # Inverse
    img = 255-image
    # build the frame
    size = image.shape
    # margin = 10
    frame = np.ones((size[0]+2*margin,size[1]+2*margin), dtype=np.uint8)*255
    frame[margin:-margin,margin:-margin] = img
    img = frame
    
    img = cv.GaussianBlur(img, (0,0),3)

    img = cv.threshold(img, 100, 255, cv.THRESH_BINARY_INV)[1]
    # edge = cv.Canny(img,100,150)

    # get the polygons from the edge image
    contours, _ = cv.findContours(img, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    
    # draw the polygons
    blank = np.zeros((img.shape[0], img.shape[1], 3), dtype=np.uint8)
    shapes = []
    for contour in contours:
        if len(contour) > 3:
            epsilon = 0.0002*cv.arcLength(contour, True)
            approx = cv.approxPolyDP(contour, epsilon, True)
            cv.drawContours(blank, [approx], 0, (255, 255, 255), -1)
            shapes.append(approx)
    maps = 255-blank
    return_size = [size[0]+2*margin, size[1]+2*margin]
    margin0=margin+5
    return return_size, contours,margin, maps[margin0:-margin0,margin0:-margin0]


def build_models(margin,size,shapes):
    L, W, H = [size[2], size[0], size[1]]
    r = cq.Workplane("front")
    r = r.pushPoints([(W/2,H/2)])
    # Build a rectangle
    rectangle =r.polyline([(0,0), (W,0), (H,W), (0,W)]).close().extrude(L)
    
    margin = margin+5
    rectangle = rectangle.polyline([(0,0), (margin,0), (margin,H), (0,H)]).close().cutThruAll()
    print(rectangle)
    rectangle = rectangle.polyline([(W-margin,0), (W,0), (W,H), (W-margin,H)]).close().cutThruAll()
    for i,pts in enumerate(shapes):

        if len(pts) < 3:
            pass
        try:
            pts = np.array(pts.reshape(-1,2),dtype=float)
            pts = pts.tolist()
            # pts.append(pts[0])
            rectangle = rectangle.polyline(pts).close().cutThruAll()
        except Exception as e :
            try:
                line = LineString(pts)
                # Simplify the geometry
                simplified_line = line.simplify(1.0, preserve_topology=False)
                # Convert simplified LineString to list of tuples
                simplified_points = list(simplified_line.coords)
                rectangle = rectangle.polyline(simplified_points).close().cutThruAll()
            except Exception as e:
                print(e)

            # print(pts)
    return rectangle

from torchvision.transforms import v2 as transforms
    

def model_building(image,thickness=50,margin=10,centercrop_size = 500):
    '''Take input image as PIL Image'''
    centercrop = transforms.CenterCrop(centercrop_size)
    image = centercrop(image)
    image = image.convert('L')
    image = np.array(image)
    size, contours, margin, shapes = get_shapes(image,margin)
    # print(size)
    length = thickness
    size.append(length)
    model = build_models(margin,size,contours)
    return model



__all__ = ['get_shapes','build_models','model_building']
if __name__ == "__main__":
    import psycopg2
    from pathlib import Path
    from PIL import Image


    # import getpass
    con = psycopg2.connect(f'host=localhost dbname=tianjiedb user=tianjie password=tianjie_XQWLAB port=5433')
    cur = con.cursor()


    from json import loads,load

    cur.execute('''SELECT *
    FROM myschema.model2gen;''')

    data = cur.fetchall()

    from pathlib import Path
    root = Path("/Users/jt35560/WorkSpace/GPTs/prj-4-gpt-structured-material/DATABASE")
    from PIL import Image
    import cv2 as cv
    from torchvision import transforms
    centercrop = transforms.CenterCrop(500)

    # random pick 20
    indata = np.array(data)[np.random.choice(len(data), 20, replace=False).astype(int)]
    for d in indata:
        print(d)
        id_ = d[0]
        src_image = d[1]
        gen_image = d[2]
        image = Image.open(root/gen_image)
        image = centercrop(image)
        image = image.convert('L')
        image = np.array(image)
        size, contours, margin, shapes = get_shapes(image)
        # print(size)
        length = 50
        size.append(length)
        model = build_models(margin,size,contours)
        model_name = f'exmodel/{id_}'
        cq.exporters.export(model,model_name+'.step')
        cq.exporters.export(model,model_name+'.stl')
        # cur.execute(f'''INSERT INTO myschema.fem_model (image, model) VALUES ('{image}', '{model}');''')
        # con.commit()
        # break
            