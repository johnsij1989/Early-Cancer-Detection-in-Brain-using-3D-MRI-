import matplotlib.pyplot as plt
import numpy as np
import cv2 as cv


def Image_Results():
    I = [300, 320, 359, 400, 455]
    Images = np.load('Images.npy', allow_pickle=True)
    GT = np.load('Groundtruth.npy', allow_pickle=True)
    UNET = np.load('Unet.npy', allow_pickle=True)
    Unet3 = np.load('Unet3+.npy', allow_pickle=True)
    RESUNET = np.load('ResUnet.npy', allow_pickle=True)
    ATUNet = np.load('Trans_Unet++.npy', allow_pickle=True)
    PROPOSED = np.load('3D_Trans_DASPP.npy', allow_pickle=True)
    for i in range(len(I)):
        plt.subplot(2, 4, 1)
        plt.title('Original')
        plt.imshow(Images[I[i]])
        plt.subplot(2, 4, 2)
        plt.title('GroundTruth')
        plt.imshow(GT[I[i]])
        plt.subplot(2, 4, 3)
        plt.title('Unet')
        plt.imshow(UNET[I[i]])
        plt.subplot(2, 4, 4)
        plt.title('Unet3+')
        plt.imshow(Unet3[I[i]])
        plt.subplot(2, 4, 4)
        plt.title('ResUnet')
        plt.imshow(RESUNET[I[i]])
        plt.subplot(2, 4, 5)
        plt.title('Trans_Unet++')
        plt.imshow(ATUNet[I[i]])
        plt.subplot(2, 4, 6)
        plt.title('PROPOSED')
        plt.imshow(PROPOSED[I[i]])
        plt.tight_layout()
        plt.show()
        cv.imwrite('./Results/Image_Results/' + 'orig-' + str(i + 1) + '.png', Images[I[i]])
        cv.imwrite('./Results/Image_Results/' + 'gt-' + str(i + 1) + '.png', GT[I[i]])
        cv.imwrite('./Results/Image_Results/' + 'Unet-' + str(i + 1) + '.png', UNET[I[i]])
        cv.imwrite('./Results/Image_Results/' + 'Unet3+-' + str(i + 1) + '.png', Unet3[I[i]])
        cv.imwrite('./Results/Image_Results/' + 'ResUnet-' + str(i + 1) + '.png', RESUNET[I[i]])
        cv.imwrite('./Results/Image_Results/' + 'Trans_Unet++-' + str(i + 1) + '.png', ATUNet[I[i]])
        cv.imwrite('./Results/Image_Results/' + 'proposed-' + str(i + 1) + '.png', PROPOSED[I[i]])


def Sample_Images():
    Orig = np.load('Images.npy', allow_pickle=True)
    ind = [150, 151, 152, 153, 154, 155]
    fig, ax = plt.subplots(2, 3)
    plt.suptitle("Sample Images")
    plt.subplot(2, 3, 1)
    plt.title('Image-1')
    plt.imshow(Orig[ind[0]])
    plt.subplot(2, 3, 2)
    plt.title('Image-2')
    plt.imshow(Orig[ind[1]])
    plt.subplot(2, 3, 3)
    plt.title('Image-3')
    plt.imshow(Orig[ind[2]])
    plt.subplot(2, 3, 4)
    plt.title('Image-4')
    plt.imshow(Orig[ind[3]])
    plt.subplot(2, 3, 5)
    plt.title('Image-5')
    plt.imshow(Orig[ind[4]])
    plt.subplot(2, 3, 6)
    plt.title('Image-6')
    plt.imshow(Orig[ind[5]])
    plt.show()

    cv.imwrite('./Results/Sample_Images/' + 'Image_1.png', Orig[ind[0]])
    cv.imwrite('./Results/Sample_Images/' + 'Image_2.png', Orig[ind[1]])
    cv.imwrite('./Results/Sample_Images/' + 'Image_3.png', Orig[ind[2]])
    cv.imwrite('./Results/Sample_Images/' + 'Image_4.png', Orig[ind[3]])
    cv.imwrite('./Results/Sample_Images/' + 'Image_5.png', Orig[ind[4]])
    cv.imwrite('./Results/Sample_Images/' + 'Image_6.png', Orig[ind[5]])


if __name__ == '__main__':
    Image_Results()
    # Sample_Images()
