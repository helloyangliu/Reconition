# 陈皮年份识别 - 微信小程序

基于AI的陈皮年份识别系统，支持上传陈皮图片，智能预测年份和置信度。

## 项目结构

```
e:\emptyProject\
├── best_chenpi_year_model.h5      # 训练好的模型
├── server/                          # Flask服务器
│   ├── app.py                       # 主应用文件
│   ├── requirements.txt             # Python依赖
│   └── start_server.py              # 启动脚本
└── miniprogram/                     # 微信小程序
    ├── app.js                       # 小程序主逻辑
    ├── app.json                     # 小程序配置
    ├── app.wxss                     # 全局样式
    ├── pages/                       # 页面
    │   ├── index/                   # 首页
    │   │   ├── index.js
    │   │   ├── index.json
    │   │   ├── index.wxml
    │   │   └── index.wxss
    │   └── result/                  # 结果页
    │       ├── result.js
    │       ├── result.json
    │       ├── result.wxml
    │       └── result.wxss
    ├── project.config.json          # 项目配置
    └── sitemap.json                 # 站点地图
```

## 功能特点

- ✅ 图片上传：支持从相册或相机选择图片
- ✅ AI识别：基于ResNet50模型进行年份预测
- ✅ 置信度分析：显示预测置信度和Top3预测结果
- ✅ 美观界面：现代化UI设计，用户体验良好
- ✅ 快速响应：优化模型加载和预测流程

## 部署步骤

### 1. 服务器部署

#### 安装依赖

```bash
cd server
pip install -r requirements.txt
```

#### 启动服务器

```bash
# 方式1：直接启动
python app.py

# 方式2：使用启动脚本
python ../start_server.py
```

服务器将在 `http://localhost:5000` 启动。

#### 配置服务器地址

如果部署到服务器，需要修改小程序的配置：

打开 `miniprogram/app.js`，修改 `serverUrl`：

```javascript
globalData: {
  // 本地测试
  serverUrl: 'http://localhost:5000',
  
  // 部署到服务器后修改为实际地址
  // serverUrl: 'http://your-domain.com',
  // serverUrl: 'https://your-domain.com',
  
  predictUrl: '/predict'
}
```

### 2. 小程序部署

#### 配置AppID

打开 `miniprogram/project.config.json`，修改 `appid` 为你的小程序AppID。

```json
{
  "appid": "your_actual_appid_here"
}
```

#### 配置服务器域名

在微信小程序后台配置服务器白名单：

1. 登录[微信公众平台](https://mp.weixin.qq.com/)
2. 进入"开发" -> "开发管理" -> "开发设置"
3. 在"服务器域名"中添加：
   - request合法域名：你的服务器域名
   - uploadFile合法域名：你的服务器域名

#### 本地测试

如果使用微信开发者工具本地测试，可以跳过域名配置：

1. 打开微信开发者工具
2. 导入 `miniprogram` 目录
3. 在右上角点击"详情" -> "本地设置"
4. 勾选"不校验合法域名、web-view（业务域名）、TLS版本以及HTTPS证书"

#### 运行小程序

1. 在微信开发者工具中打开项目
2. 点击"编译"即可预览小程序
3. 真机调试需在微信中扫描二维码

## API接口

### POST /predict

上传陈皮图片进行预测。

**请求参数：**
- image: 图片文件（multipart/form-data）

**响应示例：**

成功：
```json
{
  "code": 200,
  "message": "预测成功",
  "data": {
    "predicted_year": 5,
    "confidence": 0.95,
    "top3_predictions": [
      {
        "year": 5,
        "probability": 0.95
      },
      {
        "year": 4,
        "probability": 0.03
      },
      {
        "year": 6,
        "probability": 0.02
      }
    ]
  }
}
```

失败：
```json
{
  "error": "错误信息",
  "code": 400
}
```

## 使用说明

1. 点击上传区域选择陈皮图片
2. 点击"开始识别"按钮
3. 等待服务器返回预测结果
4. 查看预测年份和置信度
5. 可查看Top3预测结果
6. 点击"重新识别"继续上传其他图片

## 注意事项

- 确保上传的图片清晰、光线充足
- 图片支持格式：JPG、PNG、GIF、BMP
- 预测结果仅供参考
- 建议结合专业鉴定意见

## 技术栈

- **后端**：Flask + TensorFlow + Keras
- **前端**：微信小程序
- **模型**：ResNet50（预训练模型）

## 常见问题

### Q: 小程序无法连接服务器

A: 检查以下几点：
1. 服务器是否正常运行
2. 服务器地址配置是否正确
3. 是否在微信开发者工具中关闭了域名校验（本地测试）
4. 是否在微信公众平台配置了合法域名（正式环境）

### Q: 识别失败

A: 可能的原因：
1. 图片格式不支持
2. 图片质量过低
3. 服务器模型未加载
4. 网络连接问题

### Q: 如何部署到生产环境

A: 建议使用云服务器（如腾讯云、阿里云）：
1. 购买云服务器
2. 安装Python环境和依赖
3. 使用Gunicorn或uWSGI部署Flask应用
4. 配置Nginx反向代理
5. 使用SSL证书配置HTTPS
6. 在微信小程序后台配置服务器域名

## 许可证

MIT License
