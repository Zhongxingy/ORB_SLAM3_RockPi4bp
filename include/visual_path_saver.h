
#ifndef VISUAL_PATH_SAVER_H
#define VISUAL_PATH_SAVER_H

//------incude------
#include<iostream>
#include<vector>
#include<fstream>
#include<sys/stat.h>
#include<sys/types.h>
#include<opencv2/opencv.hpp>
#include<algorithm>			//sort
#include<thread>
#include<chrono>
#include<Eigen/Core>
#include<Eigen/Dense>
#include<opencv2/core/eigen.hpp>
#include<future>
#include<iomanip>


#include"System.h"
#include"Map.h"
#include"KeyFrame.h"
#include"Tracking.h"

using namespace std;		//命名空间

//------datastructure------
struct KeyFrameData {
	int ID;
	double timestamp;
	int numFeatures;
	float x,y;
	float yaw;
	cv::Mat pose;		//4x4位姿矩阵，是中间获取坐标和朝向角度的时候用到的，是原始的位姿数据Tcw
	cv::Mat descriptors;
	vector<cv::KeyPoint> keypoints;			//特征点
};


//------class------
class VisualPathSaver {
	public:
		VisualPathSaver(ORB_SLAM3::System* pSLAM);			//构造函数
		
		~VisualPathSaver();				//析构函数
		
		vector<ORB_SLAM3::KeyFrame*>GetSortedKeyFrame();				//获取所有排序好的关键帧
		
		KeyFrameData ExtractKeyFrameData(ORB_SLAM3::KeyFrame* pKF);			//关键帧数据提取

		float ComputeYawFromPose(cv::Mat Tcw);

		bool SaveKeyFrameList(const string &path_dir,const vector<KeyFrameData> &kfdatalist);
		bool SaveVisualPath(const string &path_dir);
		bool SaveDescriptors(const string &filename,const cv::Mat &descriptors);
		bool SaveKeyPoints(const string &filename,const vector<cv::KeyPoint> &keypoints);
		

	private:
		ORB_SLAM3::System* mpSLAM;		//slam系统的指针
		ORB_SLAM3::Atlas* mpAtlas;			//用于获取地图
};
#endif


