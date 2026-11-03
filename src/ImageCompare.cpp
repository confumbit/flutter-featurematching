//
// Created by Junseo Youn on 2023/04/09.
// Modified by confumbit on 2024/01/06.
//

#include "DebugLogger.h"
#include "ImageCompare.h"

std::stringstream streamSelectMatches;

ImageCompare::ImageCompare()
{
    clahe = createCLAHE();
    matrix = Mat::zeros(3, 3, CV_64F);
    matrix.at<double>(0, 0) = 1;
    matrix.at<double>(1, 1) = 1;
    matrix.at<double>(2, 2) = 1;
}

ImageCompare::~ImageCompare()
{
    cvMatchers->clear();
    cvMatchers.release();
    cvMatchers = nullptr;
    cvDetector->clear();
    cvDetector.release();
    cvDetector = nullptr;
    clahe.release();
    clahe = nullptr;
    keypointsMarkers.clear();
    keypointsQuery.clear();
    descriptorsMarkers.clear();
    descriptorsQuery.release();
    imageQuery.release();
    imageQueryAligned.release();
    imageMarker.release();
    imageMarkerMasked.release();
    imageMaskMarker.release();
    imageMaskQuery.release();
    imageEqualizedMarker.release();
    imageEqualizedQuery.release();
}

void ImageCompare::setDetector(const Ptr<Detector> &detector)
{
    this->cvDetector = detector;
}

void ImageCompare::setMatchers(const Ptr<Matcher> &matcher)
{
    this->cvMatchers = matcher;
}

bool ImageCompare::compare()
{
    std::vector<std::vector<DMatch>> createMatches;
    if (descriptorsMarkers.back().empty() || descriptorsQuery.empty())
    {
        logger_e("descriptors is empty");
        logger_e("descriptorsMarker: %d, descriptorsQuery: %d", descriptorsMarkers.back().empty(),
                 descriptorsQuery.empty());
        return false;
    }
    try
    {
        // Compare the query image (descriptorsQuery) with all the marker images (descriptorsMarkers) and store the best <Contstants::knn> matches in createMatches
        // createMatches[i] corresponds to the i-th best match
        cvMatchers->knnMatch(descriptorsQuery, descriptorsMarkers, createMatches, Constants::knn);
    }
    catch (const cv::Exception &e)
    {
        logger_e("compare - knnMatch - cv::Exception: %s", e.what());
        return false;
    }
    catch (const std::exception &e)
    {
        logger_e("compare - knnMatch - std::exception: %s", e.what());
        return false;
    }

    // vector to store number of matches in each image
    std::vector<int> matchesNumByImg(descriptorsMarkers.size());
    // vector to store all the matches after the ratio test (each DMatch has matched point in the query and the marker with the index of the marker image where the match was found)
    std::vector<DMatch> selectedMatches;
    selectedMatches.reserve(createMatches.size());
    // applying the ratio test and storing the good matches in selectedMatches
    for (auto &match : createMatches)
    {
        if (match[0].distance < Constants::threshold * match[1].distance)
        {
            selectedMatches.emplace_back(match[0].queryIdx, match[0].trainIdx, match[0].imgIdx, match[0].distance);
            matchesNumByImg[match[0].imgIdx] += 1;
        }
    }

    // if number of matches in the marker with the most matches is lesser than or equal to 4 then return no matches
    int maxMatches = 0;
    for (size_t i = 0; i < matchesNumByImg.size(); i++)
    {
        if (matchesNumByImg[i] > maxMatches)
        {
            maxMatches = matchesNumByImg[i];
            matchedImgIdx = i;
        }
    }
    if (matchesNumByImg[matchedImgIdx] <= 4)
    {
        matchesNumByImg.clear();
        createMatches.clear();
        selectedMatches.clear();
        return false;
    }

    // populate tarPoints and qryPoints with matched points of the marker with the highest matches
    size_t numMatches = matchesNumByImg[matchedImgIdx];
    std::vector<cv::Point2f> tarPoints;
    tarPoints.reserve(numMatches);
    std::vector<cv::Point2f> qryPoints;
    qryPoints.reserve(numMatches);
    for (size_t i = 0; i < selectedMatches.size(); ++i)
    {
        const auto &match = selectedMatches[i];
        if (match.imgIdx == matchedImgIdx)
        {

            tarPoints.emplace_back(keypointsMarkers[matchedImgIdx][match.trainIdx].pt);
            qryPoints.emplace_back(keypointsQuery[match.queryIdx].pt);
        }
    }

    std::vector<cv::Point2f> mappedPointsMarker(tarPoints);
    std::vector<cv::Point2f> mappedPointsQuery(qryPoints);

    cv::Mat mask;
    // Compute perspective transformation matrix (we use the marker with the highest matches only to compute the homography and the mask is also only applicable to that image)
    Mat H = findHomography(mappedPointsMarker, mappedPointsQuery, RANSAC, 1.0, mask);

    // Building a string stream with coords of matched features of marker image with max matches
    int numAfterMask = 0;
    streamSelectMatches.str("");
    for (size_t i = 0; i < numMatches; ++i)
    {
        if ((unsigned int)mask.at<uchar>(i))
        {
            streamSelectMatches << round(qryPoints[i].x * 10) / 10 << ","
                                << round(qryPoints[i].y * 10) / 10 << ":"
                                << round(tarPoints[i].x * 10) / 10 << ","
                                << round(tarPoints[i].y * 10) / 10 << ";";
            numAfterMask++;
        }
    }

    // appending the string stream with matches from the other marker images
    for (size_t j = 0; j < matchesNumByImg.size(); j++)
    {
        if (j != matchedImgIdx)
        {
            int numby = 0;
            streamSelectMatches << "#" << j << "*";
            for (size_t i = 0; i < matchesNumByImg[j]; ++i)
            {
                const auto &match = selectedMatches[i];
                if (match.imgIdx == j)
                {

                    const auto &trP = keypointsMarkers[j][match.trainIdx].pt;
                    const auto &qrP = keypointsQuery[match.queryIdx].pt;
                    streamSelectMatches << round(qrP.x * 10) / 10 << ","
                                        << round(qrP.y * 10) / 10 << ":"
                                        << round(trP.x * 10) / 10 << ","
                                        << round(trP.y * 10) / 10 << ";";
                }
            }
        }
    }

    tarPoints.clear();
    qryPoints.clear();

    // 원근 변환 실패시 실패 처리
    if (H.data == nullptr)
    {
        createMatches.clear();
        selectedMatches.clear();
        H.release();
        mappedPointsMarker.clear();
        mappedPointsQuery.clear();
        return false;
    }

    // 원근 변환 행렬 역행렬 계산
    Mat M = H.inv();
    M /= M.at<double>(2, 2);

    // 이미지 원근 변환
    imageQueryAligned.release();
    warpPerspective(imageQuery, imageQueryAligned, M, imageQuery.size());

    // Create Mask
    imageMaskQuery.release();
    imageMaskQuery = Mat::ones(imageQuery.size(), CV_8U);

    // Create a mask to remove parts that do not correspond to the image being compared
    imageMarkerMasked.release();
    imageMarkerMasked = imageMarker.clone();
    for (int row = 0; row < imageQueryAligned.rows; row++)
    {
        for (int column = 0; column < imageQueryAligned.cols; column++)
        {
            if (imageQueryAligned.at<uint8_t>(row, column) == 0)
            {
                imageMarkerMasked.at<uint8_t>(row, column) = 0;
                imageMaskQuery.at<uint8_t>(row, column) = 0;
            }
        }
    }

    // ExportImg 사용시 아래 주석 처리
    matchesNumByImg.clear();
    createMatches.clear();
    selectedMatches.clear();
    H.release();
    M.release();
    mappedPointsMarker.clear();
    mappedPointsQuery.clear();
    return true;
}

bool ImageCompare::setMarker(cv::Mat marker)
{
    imageMarker.release();
    imageMarker = marker.clone();
    if (imageMarker.empty())
    {
        logger_e("[ImageCompare] marker image is empty");
        return false;
    }
    // keypointsMarker.clear();
    // descriptorsMarkers[currentMarker].release();

    // add an element to be populated by new marker's keypoints and descriptors and increase the curIdx value
    keypointsMarkers.emplace_back();
    descriptorsMarkers.emplace_back();
    int curIdx = (int)descriptorsMarkers.size() - 1;

    cvDetector->detectAndCompute(imageMarker, noArray(), keypointsMarkers[curIdx], descriptorsMarkers[curIdx]);

    // add new marker's descriptors to the descriptor collection
    cvMatchers->add(descriptorsMarkers[curIdx]);
    marker.release();
    // description markers is empty
    if (descriptorsMarkers[curIdx].empty())
    {
        logger_e("[ImageCompare] marker descriptions is empty");
        return false;
    }
    if (descriptorsMarkers[curIdx].rows < Constants::knn)
    {
        return false;
    }
    return true;
}

bool ImageCompare::setQuery(cv::Mat query)
{
    imageQuery.release();
    imageQuery = query.clone();
    if (imageQuery.empty())
    {
        return false;
    }
    keypointsQuery.clear();
    descriptorsQuery.release();
    cvDetector->detectAndCompute(imageQuery, noArray(), keypointsQuery, descriptorsQuery);
    cvMatchers->clear();
    cvMatchers->add(descriptorsMarkers);
    cvMatchers->add(descriptorsQuery);
    query.release();
    if (descriptorsQuery.empty())
    {
        return false;
    }
    if (descriptorsQuery.rows < Constants::knn)
    {
        return false;
    }
    return compare();
}

// This function has been modified to return a string containing coordinates of matched features,
// the string is in the format <queryImage_x_coord>,<queryImage_y_coord>:<targetImage_x_coord>,<targetImage_y_coord>;...
const char *ImageCompare::getConfidenceRate()
{
    if (imageMarkerMasked.empty() || imageQueryAligned.empty())
    {
        return "-1";
    }

    // calculating similarity value (0 to 1)
    Mat res;
    clahe->apply(imageMarker, imageEqualizedMarker);
    clahe->apply(imageQueryAligned, imageEqualizedQuery);
    matchTemplate(imageEqualizedMarker, imageEqualizedQuery, res,
                  TemplateMatchModes::TM_CCORR_NORMED,
                  imageMaskQuery);
    float similarity = res.at<float>(0, 0);
    similarity = round(similarity * 1000) / 1000;

    streamSelectMatches << "";
    const std::string &temp = streamSelectMatches.str();
    streamSelectMatches.seekp(0);
    streamSelectMatches << similarity << "+" << matchedImgIdx << "*";
    streamSelectMatches << temp;
    lastResult = streamSelectMatches.str();

    return lastResult.c_str();
}

Mat ImageCompare::getImageMarker()
{
    return imageMarker;
}

Mat ImageCompare::getImageQuery()
{
    return imageQuery;
}