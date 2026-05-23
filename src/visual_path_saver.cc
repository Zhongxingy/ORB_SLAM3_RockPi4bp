
#include"visual_path_saver.h"

using namespace std;

VisualPathSaver::VisualPathSaver(ORB_SLAM3::System* pSLAM)
	: mpSLAM(pSLAM),mpAtlas(nullptr)
{
	if(mpSLAM){
		mpAtlas = mpSLAM->GetAtlas();
		if(mpAtlas){
			cout << "mpAtlas get pAtlas successfully" <<endl;
		}else{
			cerr << "pAtlas get failed" << endl;
		}
	}
}

VisualPathSaver::~VisualPathSaver(){
	mpSLAM = nullptr;
    mpAtlas = nullptr;
}

float VisualPathSaver::ComputeYawFromPose(cv :: Mat Tcw){
	cv::Mat R = Tcw.rowRange(0,3).colRange(0,3).t();
	float yaw;
	yaw = atan2(R.at<float>(1,0),R.at<float>(0,0));		//第一个是y方向向量，第二个是xfang'向量，反正切得到yaw
	return yaw;
}

KeyFrameData VisualPathSaver::ExtractKeyFrameData(ORB_SLAM3::KeyFrame* pKF){
	KeyFrameData data;

	if(!pKF){
		cerr << "ExtractKeyFrameData:pkf is empty" << endl;
		return data;
	}
	
	data.ID = pKF->mnId;
	data.timestamp = pKF->mTimeStamp;
	
	data.keypoints = pKF->mvKeys;
	data.numFeatures = data.keypoints.size();		//看特征点的size得到特征点的数量

	data.descriptors = pKF->mDescriptors.clone();		//深拷贝

	//获取位姿，计算位置和朝向角，关键帧中保存的是tcw矩阵，也就是世界→相机，我们要获取位置这些就需要转化成twc（相机→世界）来获取
	Sophus::SE3f Tcw_se3f = pKF->GetPose();
	Eigen::Matrix4f Tcw_matrix = Tcw_se3f.matrix();
	
	if(Tcw_matrix.size() > 0){		//没有empty的检查方法，要看size
		cv::eigen2cv(Tcw_matrix,data.pose);

		//需转置成twc
		cv::Mat Rwc = data.pose.rowRange(0,3).colRange(0,3).t();
		cv::Mat twc = -Rwc * data.pose.rowRange(0,3).col(3);

		data.x = twc.at<float>(0);		//float值浅拷贝
		data.y = twc.at<float>(1);

		data.yaw = ComputeYawFromPose(data.pose);
	}else{
		cerr << "旋转矩阵为空" << endl;
	}
	
	return data;
}


vector<ORB_SLAM3::KeyFrame*> VisualPathSaver::GetSortedKeyFrame(){
	if(!mpAtlas){
		cerr << "mpAtlas is empty" << endl;
		return vector<ORB_SLAM3::KeyFrame*>();
	}

	vector<ORB_SLAM3::KeyFrame*> vpKFs;

	//超时检查
	try{
		vpKFs = mpAtlas->GetAllKeyFrames();
	}catch(...){
		cerr << "获取关键帧数据异常" << endl;
		return vector<ORB_SLAM3::KeyFrame*>();
	}
	
	if(vpKFs.empty()){
		cerr << "没有关键帧" <<endl;
		return vpKFs;
	}
	
	vector<ORB_SLAM3::KeyFrame*> validKFs;
	for(auto pKF : vpKFs){
		if(pKF && !pKF->isBad()){
			validKFs.push_back(pKF);
		
}
	}
	
	//sort：sort(开始位置, 结束位置, 如何比较)
	sort(validKFs.begin(),validKFs.end(),
		[](ORB_SLAM3::KeyFrame* a, ORB_SLAM3::KeyFrame* b){
			return a->mnId < b->mnId;
		});

	cout << "get"<<vpKFs.size()<<"keyframe" << endl;
	
	return validKFs;
}

bool VisualPathSaver::SaveKeyFrameList(const string & path_dir, const vector < KeyFrameData > & kfdatalist){
	string listfile = path_dir + "/keyframelist.txt";
	ofstream file(listfile);
	if(!file.is_open()){
		cerr << "keyframelist.txt open fialed" << endl;
		return false;
	}

	file << "# id timestamp x y yaw numFeatures desc_file kypt_file"<<endl;

	for(size_t i=0;i<kfdatalist.size();i++){
		cout << "dealing:"<<i<<"/"<<kfdatalist.size()<<endl;
		const auto &kfdata = kfdatalist[i];

		char descFile[100],kyptFile[100];
		snprintf(descFile,sizeof(descFile),"%s/keyframe%04zu.desc",path_dir.c_str(),i);
		snprintf(kyptFile,sizeof(kyptFile),"%s/keyframe%04zu.kypt",path_dir.c_str(),i);

		file << kfdata.ID << " "
			 << fixed << setprecision(6) << kfdata.timestamp << " "
			 << setprecision(3)<<kfdata.x << " "
			 << setprecision(3)<<kfdata.y << " "
			 << setprecision(3)<<kfdata.yaw << " "
			 << kfdata.numFeatures << " "
			 << descFile <<" "
			 << kyptFile <<" "
			 << endl;
	}
	
	file.close();
	cout << "save kfdatalist:"<<listfile<<endl;
	return true;
}
\

bool VisualPathSaver::SaveDescriptors(const string & filename, const cv :: Mat & descriptors){
	ofstream file(filename);
	if(!file.is_open())
{
		cerr << "desc file open failed"<<endl;		//若没有就自动创建
		return false;
	}

	int rows = descriptors.rows;		//int拷贝
	int cols = descriptors.cols;
	int type = descriptors.type();
	
	file.write(reinterpret_cast<char*>(&rows),sizeof(rows));
	file.write(reinterpret_cast<char*>(&cols),sizeof(cols));
	file.write(reinterpret_cast<char*>(&type),sizeof(type));

	size_t datasize = descriptors.total() * descriptors.elemSize();
	file.write(reinterpret_cast<const char*>(descriptors.data),datasize);
		
	file.close();
	cout << "save descriptors file:"<<filename<<"("<<rows<<"*"<<cols<<")"<<endl;
	return true;
}

bool VisualPathSaver::SaveKeyPoints(const string & filename, const vector < cv :: KeyPoint > & keypoints){
	ofstream file(filename);
	if(!file.is_open()){
		cerr << "kypt file open failed"<<endl;
		return false;
	}

	int numPoints = keypoints.size();
	file.write(reinterpret_cast<char*>(&numPoints),sizeof(numPoints));

	//保存每个特征点的数据
	for(const auto &kp : keypoints){		//循环遍历每个特征点
		float x = kp.pt.x;
		float y = kp.pt.y;
		float size = kp.size;
		float angle = kp.angle;
		float response = kp.response;
		int octave = kp.octave;

		file.write(reinterpret_cast<char*>(&x),sizeof(float));			//write只接受char*类型写入
		file.write(reinterpret_cast<char*>(&y),sizeof(float));
		file.write(reinterpret_cast<char*>(&size),sizeof(float));
		file.write(reinterpret_cast<char*>(&angle),sizeof(float));
		file.write(reinterpret_cast<char*>(&response),sizeof(float));
		file.write(reinterpret_cast<char*>(&octave),sizeof(int));
	}
	
	file.close();
	cout << "save keypoints file:"<<filename<<endl;

	return true;
}

bool VisualPathSaver::SaveVisualPath(const string & path_dir){
	cout << "start save visual path to "<< path_dir << endl;
	vector<ORB_SLAM3::KeyFrame*> vpKFs = GetSortedKeyFrame();
	if(vpKFs.empty()){
		cerr << "not get sorted keyframe"<<endl;
		return false;
	}

	vector<KeyFrameData> kfdatalist;
	for(size_t i=0;i<vpKFs.size();i++){
		cout << "处理关键帧"<<i <<"/"<<vpKFs.size()<<"(ID:"<<vpKFs[i]->mnId<<")"<<endl;

		KeyFrameData data = ExtractKeyFrameData(vpKFs[i]);
		kfdatalist.push_back(data);

		char descFile[100],kyptFile[100];
		snprintf(descFile,sizeof(descFile),"%s/keyframe%04zu.desc",path_dir.c_str(),i);
		snprintf(kyptFile,sizeof(descFile),"%s/keyframe%04zu.kypt",path_dir.c_str(),i);
		
		SaveDescriptors(descFile,data.descriptors);
		SaveKeyPoints(kyptFile,data.keypoints);
	}
	
	SaveKeyFrameList(path_dir, kfdatalist);
	return true;
}


