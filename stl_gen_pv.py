
# use pyvista to build the 3D model
import pyvista as pv
import os
import numpy as np
import cv2 as cv
from torchvision.transforms import v2 as transforms


def build_model_p4_pyvista(image,thickness=50):
    centercrop = transforms.CenterCrop(500)
    '''Using Pyvista contour plot It has flip method'''
    image = centercrop(image)
    image = image.convert('L')
    image = np.array(image)
    pad = 20
    image = cv.threshold(image, 100, 255, cv.THRESH_BINARY_INV)[1]
    md = np.ones(shape=(2*image.shape[0],2*(image.shape[1]+pad))) # build embedding model
    print("model shape",md.shape)

    md[:image.shape[0],pad:image.shape[1]+pad] = image
    # reflect the image
    image = np.flipud(image)
    md[image.shape[0]:,pad:image.shape[1]+pad] = image
    image = np.fliplr(image)
    md[image.shape[0]:,pad+image.shape[1]:-pad] = image
    image = np.flipud(image)
    md[:image.shape[0],pad+image.shape[1]:-pad] = image

    # md = np.ones(shape=(image.shape[0],image.shape[1]+10)) # build embedding model
    # md[:,5:-5] = image

    image = md
    # print("image shape",image.shape)
    # plt.imshow(image)
    # plt.show()
    
    model = image[...,np.newaxis]
    model = np.repeat(model, thickness, axis=-1)
    # model = np.ones(shape=model.shape) # build whole model
    model = np.pad(model,pad_width=1,mode='constant',constant_values=0)
    print(np.unique(model[-1]))
    print(np.unique(model[1]))
    print(model.shape)

    print(len(np.where(model==1)[0]))
    grid =pv.ImageData(
        dimensions=np.array(model.shape),#+1,
        spacing = (0.1,0.1,0.1),
        origin = (-0.1,-0.1,-0.1)
    )
    
    grid.point_data['values'] = model.flatten(order='F')
    # grid.cell_data['values'] = model.flatten(order='F')

    # model = grid.threshold(1)
    model = grid.contour([1])
    # model.plot()
    model = model.extract_largest()
    
    return model



def build_model_pyvista(image,thickness=50,pad=20,pad_mode = 1):
    '''
    Input image is a PIL image
    if pad_mode = 0, no pad
    if pad_mode = 1, pad 20 pixels on two sides
    if pad_mode = 2, pad 20 pixels on all sides
    '''
    centercrop = transforms.CenterCrop(500)
    '''Using Pyvista contour plot It has flip method'''
    image = centercrop(image)
    image = image.convert('L')
    image = np.array(image)
    pad = 20
    image = cv.threshold(image, 100, 255, cv.THRESH_BINARY_INV)[1]
    
    # padding
    if pad_mode == 1:
        md = np.ones(shape=(image.shape[0],(image.shape[1]+2*pad)))
        md[:,pad:pad+image.shape[1]] = image
        image = md
    if pad_mode == 2:
        md = np.ones(shape=(image.shape[0]+2*pad,(image.shape[1]+2*pad)))
        md[pad:pad+image.shape[0],pad:pad+image.shape[1]] = image
        image = md
    
    model = image[...,np.newaxis]
    model = np.repeat(model, thickness, axis=-1) # thickness of the model
    # model = np.ones(shape=model.shape) # build whole model
    model = np.pad(model,pad_width=1,mode='constant',constant_values=0)
    print(np.unique(model[-1]))
    print(np.unique(model[1]))
    print(model.shape)

    print(len(np.where(model==1)[0]))
    grid =pv.ImageData(
        dimensions=np.array(model.shape),#+1,
        spacing = (0.1,0.1,0.1),
        origin = (-0.1,-0.1,-0.1)
    )
    
    grid.point_data['values'] = model.flatten(order='F')
    # grid.cell_data['values'] = model.flatten(order='F')

    # model = grid.threshold(1)
    model = grid.contour([1])
    # model.plot()
    model = model.extract_largest()
    
    return model
    
    
    
__all__ = ['build_model_pyvista','build_model_p4_pyvista']