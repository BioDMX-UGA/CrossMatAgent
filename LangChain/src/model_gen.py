import numpy as np
import pyvista as pv
import cv2 as cv
import cadquery as cq
from shapely.geometry import LineString
from shapely.ops import unary_union
from PIL import Image
import requests
from io import BytesIO
from base64 import b64encode
from langchain_core.messages import HumanMessage

def getImage(name):
    with open(name, "rb") as image_file:
        base64_image = b64encode(image_file.read()).decode('utf-8')
    # print(base64_image)
    image_input = {"message": [HumanMessage(content=[
            {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{base64_image}",
            },
            },
        ])], 'name':'user'}
    return image_input

def get_shapes(image): 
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
    margin = 10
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




# size, contours,margin,img = get_shapes(img)
# size = [size[0],size[1],_L]
# model = build_models(margin,size,contours)
# name = images.name[:-4]+'_'+str(length)+'_'+str(_id)  
# print(name,size)   
# # export the model
# try:
#     cq.exporters.export(model,str(export_path.joinpath(name+'.step')))
#     cq.exporters.export(model, str(export_path.joinpath(name+'.stl')))
#     export_iges_file(model,str(export_path.joinpath(name+'.iges')))
#     cv.imwrite(str(export_path.joinpath(name+'.png')), img)
# except Exception as e:
#     pass

__all__ = ['getImage', 'get_shapes', 'build_models']
