

#include "play_back_mode.h"

using namespace std;


PlaybackLocalizer::PlaybackLocalizer(const string & strVocFile, const string & strSettingsFile)
	:m_target_ID(0)
	,m_curr_ID(0)
	,m_current_x(0)
	,m_current_y(0)
	,m_current_yaw(0)
	,m_distance_target(0)
	,m_lateralError(0)
	,m_yawError(0)
	,m_blocalized(false)
	,m_lookAheadDiatance(1)
	//,mpORBextractor(nullptr)		//注意初始化
	,m_cvORB()
	,m_predescriptors()
	,m_prekeypoints()		//这两调用默认构造函数
	,m_useGPU(0)
{
	mpSLAM = new ORB_SLAM3::System(strVocFile,strSettingsFile,ORB_SLAM3::System::MONOCULAR,false);
	m_cvORB = cv::ORB::create(1000);
	//m_useGPU = m_gpuMatcher.initialize();
	if(m_useGPU){
		cout << "GPU Matcher enabled for playback localization" << endl;
	}
	cout << "play back system load success"<< endl;
}

PlaybackLocalizer::~PlaybackLocalizer(){
	if(mpSLAM){
		mpSLAM->Shutdown();
		delete mpSLAM;
	}
	/*
	if(mpORBextractor){
		delete mpORBextractor;		//注意删除
		mpORBextractor = nullptr;
	}
	*/
}


bool PlaybackLocalizer::LoadVisualPath(const string & path){
	string filename = path + "/keyframelist.txt";
	if(!LoadKeyFrameList(filename)){
		return false;
	}

	cout << "visual path get success :"<<m_path.size()<<"keyframes" << endl;
	cout << "path range : X["<<m_path.front().x<<","<<m_path.back().x
		 << "],Y["<<m_path.front().y<<","<<m_path.back().y<<"]"<<endl;

	m_target_ID = 0;
	
	return true;
}

bool PlaybackLocalizer::LoadKeyFrameList(const string & filename){
	ifstream file(filename);		//getline只接受输入文件流
	if(!file.is_open()){
		cerr << "keyframelist open failed" << endl;
		return false;
	}

	cout << "keyframelist open success" << endl;
	string line;
	WayPoint wp;
	m_path.clear();

	while(getline(file,line)){
		if(line.empty() || line[0] == '#') continue;

		istringstream iss(line);
		iss >> wp.id >> wp.timestamp >> wp.x >> wp.y >> wp.yaw >> wp.numFeatures >> wp.desc_file >> wp.kypt_file;

		m_path.push_back(wp);
	}

	cout << "all keyframe loaded" << endl;
	file.close();
	return !m_path.empty();
}

cv::Mat PlaybackLocalizer::LoadDescriptors(const string & filename){
	ifstream file(filename,ios::binary);
	if(!file.is_open()){
		cerr << "open desc file failed"<<endl;
		return cv::Mat();
	}

	//cout << "desc open success"<<endl;

	int rows,cols,type;
	file.read((char*)&rows,sizeof(int));
	file.read((char*)&cols,sizeof(int));
	file.read((char*)&type,sizeof(int));

	cv::Mat descriptors(rows,cols,type);
	file.read((char*)descriptors.data,rows * cols * descriptors.elemSize());	//注意是谁×谁

	//cout << "desc read success"<<endl;
	
	file.close();
	return descriptors;
}

vector<cv::KeyPoint> PlaybackLocalizer::LoadKeypoints(const string & filename){
	ifstream file(filename,ios::binary);
	if(!file.is_open()){
		cerr << "open kypt file failed"<<endl;
		return vector<cv::KeyPoint>();
	}
	
	//cout << "kypt open success"<<endl;

	int numKeypoints;
	file.read((char*)&numKeypoints,sizeof(int));
	
	vector<cv::KeyPoint> keypoints(numKeypoints);		//先分配空间，注意用法
	float x,y,size,angle,response;
	int octave;

	for(size_t i=0;i<numKeypoints;i++){
		file.read((char*)&x,sizeof(float));
		file.read((char*)&y,sizeof(float));
		file.read((char*)&size,sizeof(float));
		file.read((char*)&angle,sizeof(float));
		file.read((char*)&response,sizeof(float));
		file.read((char*)&octave,sizeof(int));

		keypoints[i] = cv::KeyPoint(x,y,size,angle,response,octave);
	}

	//cout << "kypt read success"<< endl;
	file.close();
	return keypoints;
}

bool PlaybackLocalizer::LocalizeInMap(const cv :: Mat & im){
	if(m_target_ID >= m_path.size()){
		cout << "All targets reatched" << endl;
		return false;
	}
	cv::Mat processed;
	if(im.type() != CV_8U){
		if(im.channels() == 3){
			cv::cvtColor(im,processed,cv::COLOR_BGR2GRAY);
		}else{
			im.convertTo(processed,CV_8U);
		}
	}else{
		processed = im;
	}

	//cout << "Processed image :"<<processed.cols << "x" << processed.rows
	//	 << "type=" << processed.type() << endl;

	/*
	if(mpORBextractor == nullptr){
		mpORBextractor = new ORB_SLAM3::ORBextractor(1000,1.2,8,20,7);//默认值用以初始化

		if(mpORBextractor == nullptr){
			cout << "mpORBextractor init failed"<<endl;
			return false;
		}
		cout << "ORBextractor created successfully" << endl;
	}
	*/
	
	cv::Mat currDescriptors;
	vector<cv::KeyPoint> currKeypoints;
	vector<int> VLappingArea;	//用不上但要传
	
	
	if(!processed.isContinuous()){
		processed = processed.clone();
	}
	/*
	//调用orb特征提取器
	
	try {
	    (*mpORBextractor)(processed, cv::Mat(), currKeypoints, currDescriptors, VLappingArea);
	} catch(const std::exception& e) {
	    cerr << "ORB extraction exception: " << e.what() << endl;
	    return false;
	} catch(...) {
	    cerr << "ORB extraction unknown error" << endl;
	    return false;
	}

	*/

	m_cvORB->detectAndCompute(processed,cv::Mat(),currKeypoints,currDescriptors);

	if(currKeypoints.empty()){
		cout << "no features extracted in current frame"<<endl;
		return false;
	}

	static bool firstframe = true;		//静态变量表示仅初始化一次，用以记录是不是第一帧，后续再调用不会再初始化
	if(firstframe){
		m_predescriptors = currDescriptors.clone();		//深拷贝
		m_prekeypoints = currKeypoints;
		cout << "first frame is deal"<<endl;
		firstframe = false;
		return false;
	}

	//再次调用后，则开始定位，此时至少有两帧
	 int bestmatchID = -1;
	 float bestScore = 0;
	
	 /*
	 if(!m_useGPU){
		vector<cv::Mat> allKeyframeDescs;
		allKeyframeDescs.reserve(m_path.size());

		for(size_t i = 0 ;i< m_path.size();i++){
			cv::Mat kfDescriptors = LoadDescriptors(m_path[i].desc_file);
			allKeyframeDescs.push_back(kfDescriptors);
		}

		vector<int> gpuMatches;
		if(m_gpuMatcher.batchMatch(currDescriptors,allKeyframeDescs,gpuMatches)){
			vector<int> keyframeScore(m_path.size(),0);	
			for(size_t i = 0;i<gpuMatches.size();i++){
				if(gpuMatches[i]>=0 && gpuMatches[i] < (int)m_path.size()){
					keyframeScore[gpuMatches[i]]++;
				}
			}

			for(size_t i = 0;i<keyframeScore.size();i++){
				if(keyframeScore[i] > bestScore){
					bestScore = keyframeScore[i];
					bestmatchID = i;
				}
			}

			cout << "[GPU]best match ID:"<<bestmatchID <<" score:"<<bestScore<<endl;
		}else{
			cout << "GPU match failed,falling back to CPU"<<endl;
			m_useGPU = false;
		}
	}
	*/
	//if(m_useGPU){
		for(size_t i=0;i<m_path.size();i++){		//m_path在获取路径的时候已经拿到
			cv::Mat kfDescriptors = LoadDescriptors(m_path[i].desc_file);
			vector<cv::KeyPoint> kfKeypoints = LoadKeypoints(m_path[i].kypt_file);

			//计算出匹配分数
			cv::BFMatcher matcher(cv::NORM_HAMMING);	//hamming
			vector<cv::DMatch> matches;
			matcher.match(currDescriptors, kfDescriptors, matches);

			float score = 0;
			for(auto &match : matches){
				if(match.distance < 30) score++;		//汉明距离
			}

			if(score > bestScore){
				bestScore = score;
				bestmatchID = i;
			}


			cout << "[CPU]best match ID is :"<<bestmatchID
					<< " bestscore is :"<<bestScore << endl;
		}

		//找到匹配
		if(bestmatchID >= 0 && bestScore > 10){
			m_current_x = m_path[bestmatchID].x;		//更新了位置
			m_current_y = m_path[bestmatchID].y;
			m_current_yaw = m_path[bestmatchID].yaw;
			m_curr_ID = bestmatchID;
			m_target_ID = bestmatchID + 1;


			cout << "best match kf is :"<<bestmatchID
					<< " bestscore is :"<<bestScore << endl;

			//配成功，更新上一帧，准备下一帧，上一帧用于小范围匹配
			m_predescriptors = currDescriptors.clone();		//深拷贝
			m_prekeypoints = currKeypoints;
			m_blocalized = true;
			return true;
		}else{
			m_blocalized = false;
		}
	//}
	return false;
}

bool PlaybackLocalizer::UpdateTarget(){
	if(m_path.empty() || m_target_ID >= (int)m_path.size()) return false;

	//计算当前位置到目标点的距离
	double dx = m_path[m_target_ID].x - m_current_x;
	double dy = m_path[m_target_ID].y - m_current_y;
	m_distance_target = sqrt(dx*dx+dy*dy);	//这个距离会一直更新，但是未到达就不会切换

	if(m_distance_target < 0.2 && m_target_ID < (int)m_path.size()-1){		//注意逻辑，且不是最后一个目标点才继续
		m_target_ID++;
		cout << "the robot has reached the target waypoint:"<<m_target_ID-1
			 << "change target waypoint:"<<m_target_ID<<endl;
		return true;
	}else{
		return false;
	}
}

void PlaybackLocalizer::ComputeDeviations(){
	//有关于现在的位姿成员变量已经全部更新，且获得了目标点，这里计算的偏差主要是用于pid控制，需要的是：横向偏差，
	if(m_path.empty() || m_target_ID >= (int)m_path.size()) return;
	const auto &target = m_path[m_target_ID];

	double dx = target.x - m_current_x;
	double dy = target.y - m_current_y;

	double target_angle = atan2(dy,dx);		//计算目标点方向的角度

	double alpha = target_angle - m_current_yaw;

	//规范化
	while(alpha > M_PI) alpha -= 2 * M_PI;
	while(alpha < -M_PI) alpha += 2 * M_PI;

	//横向
	double lookaheadDistance = min(m_lookAheadDiatance,m_distance_target);		//都要double类型
	m_lateralError = lookaheadDistance*sin(alpha);

	//朝向
	double yaw_error = target.yaw - m_current_yaw;
	while(yaw_error > M_PI) yaw_error -= 2 * M_PI;
	while(yaw_error < -M_PI) yaw_error += 2 * M_PI;
	m_yawError = yaw_error;

	cout << fixed << setprecision(3);
	cout << "target point :"<<m_target_ID<<" distance :"<<m_distance_target
		 << " lateral error :"<<m_lateralError
		 << " angle error :"<<m_yawError<<endl;
	
}

void PlaybackLocalizer::ProcessFrame(const cv :: Mat & im){		//有帧进来就调用，存在问题
	//定位
	m_blocalized = LocalizeInMap(im);
	if(m_blocalized){
		UpdateTarget();
		ComputeDeviations();
	}
}


//提供给程序访问私有数据的接口函数
void PlaybackLocalizer::GetCurrentPose(float &curr_x, float &curr_y, float &curr_yaw){
	curr_x = m_current_x;
	curr_y = m_current_y;
	curr_yaw = m_current_yaw;
}

void PlaybackLocalizer::GetDeviations(float &lateralErr, float &yawErr, double &disTarget){
	lateralErr = m_lateralError;
	yawErr = m_yawError;
	disTarget = m_distance_target;
}

int PlaybackLocalizer::GetTargetID(){
	return m_target_ID;
}

int PlaybackLocalizer::GetCurrentID(){
	return m_curr_ID;
}
