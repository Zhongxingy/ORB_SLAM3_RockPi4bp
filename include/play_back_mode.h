
#ifndef PLAY_BACK_MODE__
#define PLAY_BACK_MODE__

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
#include<opencv2/highgui/highgui.hpp>
#include<opencv2/imgproc/imgproc.hpp>
#include<opencv2/features2d.hpp>


#include<future>
#include<iomanip>

#include"System.h"
#include"Map.h"
#include"KeyFrame.h"
#include"gpu_matcher.h"

using namespace std;

struct WayPoint{		//以航点作为数据结构
	//id timestamp x y yaw numFeatures desc_file kypt_file
	int id;
	double timestamp;

	float x;
	float y;
	float yaw;

	int numFeatures;

	string desc_file;
	string kypt_file;
};

class PlaybackLocalizer{
	public:
		PlaybackLocalizer(const string &strVocFile,const string &strSettingsFile);
		~PlaybackLocalizer();
		
		bool LoadVisualPath(const string &path);
		bool LoadKeyFrameList(const string &filename);
		cv::Mat LoadDescriptors(const string &filename);			//辅助
		vector<cv::KeyPoint> LoadKeypoints(const string &filename);				//辅助
			
		void ProcessFrame(const cv::Mat &im);

		void GetCurrentPose(float &curr_x,float &curr_y,float &curr_yaw);
		void GetDeviations(float &lateralErr,float &yawErr,double &disTarget);
		int GetTargetID();
		int GetCurrentID();
		bool IsLocalized() const {return m_blocalized;};


	private:
		ORB_SLAM3::System* mpSLAM;
		//ORB_SLAM3::Atlas* mpAtlas;

		vector<WayPoint> m_path;	//就是每一个航点的数据

		int m_target_ID;		//目标关键帧的id
		int m_curr_ID;
		
		//current pose
		float m_current_x;
		float m_current_y;
		float m_current_yaw;

		float m_lateralError;
		float m_yawError;
		double m_distance_target;

		bool m_blocalized;

		//预瞄距离
		double m_lookAheadDiatance;

		//定位用
		//ORB_SLAM3::ORBextractor* mpORBextractor;
		cv::Ptr<cv::ORB> m_cvORB;
		cv::Mat m_predescriptors;
		vector<cv::KeyPoint> m_prekeypoints;
		//GPUMatcher m_gpuMatcher;

		//私有成员函数
		bool LocalizeInMap(const cv::Mat &im);
		bool UpdateTarget();
		void ComputeDeviations();
		bool m_useGPU;
};


#endif



